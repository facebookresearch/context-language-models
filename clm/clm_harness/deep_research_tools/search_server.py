# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""BrowseComp-Plus dense-retrieval service (Qwen3-Embedding-8B + FAISS).

Serves the BrowseComp-Plus corpus (``Tevatron/browsecomp-plus-corpus``) with the
prebuilt Qwen3-Embedding-8B index (``Tevatron/browsecomp-plus-indexes``,
``qwen3-embedding-8b/*.pkl``) over a small HTTP API:

    GET  /health                         -> {"status", "n_docs", "n_vectors", "dim"}
    POST /search {"query", "k" | "topn"} -> {"query", "results": [{"id", "docid", "url",
                                             "title", "snippet", "score"}]}
    POST /doc    {"docid"}               -> {"docid", "url", "text"}

Retrieval: each index pickle holds ``(embeddings, docids)``. The embeddings are
L2-normalised and added to an exact inner-product index (``faiss.IndexFlatIP``),
so the score is the cosine similarity. The query is encoded with
``SentenceTransformer(Qwen3-Embedding-8B)`` in float16 with the model's ``query``
prompt and normalised. ``/doc`` returns the first ``--doc-max-chars`` (30,000)
characters of a document; ``acm/bcp_retrieval.py`` then cuts the text the agent sees
to 8,192 tokens.

  python search_server.py --data-dir bcp_data --host 127.0.0.1 --port 8809

``--port 0`` picks a free port; ``--url-file`` receives the URL once the
service is ready. Requirements: ``faiss-cpu``, ``sentence-transformers``,
``torch``, ``pyarrow``, ``numpy``. The query encoder runs on a GPU when one is
visible (about 16 GB in float16); FAISS runs on the CPU.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pickle
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np

ADD_CHUNK = 100_000


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class Retriever:
    def __init__(self, corpus_dir: str, index_glob: str, embed_model: str, device: str | None,
                 snippet_chars: int, doc_max_chars: int, max_k: int) -> None:
        self.snippet_chars = snippet_chars
        self.doc_max_chars = doc_max_chars
        self.max_k = max_k
        self.lock = threading.Lock()
        # Load the encoder before importing faiss: some faiss GPU wheels bundle a CUDA
        # runtime that breaks torch's GEMMs when it is loaded first.
        self.encoder = self._load_encoder(embed_model, device)
        self.text, self.url = self._load_corpus(corpus_dir)
        self.index, self.docids = self._load_index(index_glob)

    @staticmethod
    def _load_encoder(name: str, device: str | None):
        from sentence_transformers import SentenceTransformer

        log(f"loading query encoder {name} ...")
        enc = SentenceTransformer(name, device=device,
                                  model_kwargs={"torch_dtype": "float16"},
                                  tokenizer_kwargs={"padding_side": "left"})
        log(f"encoder ready on {enc.device}, dtype {next(enc.parameters()).dtype}")
        return enc

    @staticmethod
    def _load_corpus(corpus_dir: str) -> tuple[dict[str, str], dict[str, str]]:
        import pyarrow.parquet as pq

        files = sorted(glob.glob(os.path.join(corpus_dir, "**", "*.parquet"), recursive=True))
        if not files:
            raise FileNotFoundError(f"no corpus parquet files under {corpus_dir}")
        text: dict[str, str] = {}
        url: dict[str, str] = {}
        for fp in files:
            t = pq.read_table(fp, columns=["docid", "text", "url"])
            for d, x, u in zip(t.column("docid").to_pylist(), t.column("text").to_pylist(),
                               t.column("url").to_pylist()):
                text[str(d)] = x or ""
                url[str(d)] = u or ""
        log(f"corpus: {len(text):,} documents from {len(files)} files")
        return text, url

    @staticmethod
    def _load_index(index_glob: str):
        import faiss

        files = sorted(glob.glob(index_glob))
        if not files:
            raise FileNotFoundError(f"no index pickle matches {index_glob}")
        index, docids = None, []
        for fp in files:
            with open(fp, "rb") as fh:
                emb, look = pickle.load(fh)
            docids.extend(str(x) for x in look)
            if index is None:
                index = faiss.IndexFlatIP(int(emb.shape[1]))
            for s in range(0, emb.shape[0], ADD_CHUNK):
                chunk = np.ascontiguousarray(emb[s:s + ADD_CHUNK], dtype=np.float32)
                faiss.normalize_L2(chunk)
                index.add(chunk)
            del emb
        if index.ntotal != len(docids):
            raise ValueError(f"index has {index.ntotal} vectors but {len(docids)} docids")
        log(f"index: {index.ntotal:,} vectors of dim {index.d} from {len(files)} files")
        return index, docids

    def search(self, query: str, k: int) -> dict[str, Any]:
        k = max(1, min(int(k or 10), self.max_k))
        query = (query or "").strip()
        if not query:
            return {"query": query, "results": [], "error": "empty query"}
        with self.lock:
            q = self.encoder.encode([query], prompt_name="query", normalize_embeddings=True,
                                    convert_to_numpy=True).astype(np.float32)
            scores, rows = self.index.search(q, k)
        results = []
        for rank, (score, row) in enumerate(zip(scores[0].tolist(), rows[0].tolist()), 1):
            if row < 0:
                continue
            docid = self.docids[row]
            text = self.text.get(docid, "")
            results.append({
                "id": rank, "docid": docid, "url": self.url.get(docid, ""),
                "title": text.strip().split("\n", 1)[0][:120] if text else docid,
                "snippet": " ".join(text.split())[:self.snippet_chars],
                "score": round(float(score), 4),
            })
        return {"query": query, "results": results}

    def doc(self, docid: str) -> dict[str, Any]:
        docid = str(docid).strip()
        text = self.text.get(docid)
        if text is None:
            return {"docid": docid, "error": "docid not found"}
        return {"docid": docid, "url": self.url.get(docid, ""), "text": text[:self.doc_max_chars]}


def make_handler(r: Retriever):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            if self.path.rstrip("/") in ("", "/health"):
                self._send(200, {"status": "ok", "n_docs": len(r.text),
                                 "n_vectors": r.index.ntotal, "dim": r.index.d})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(n) or b"{}") if n else {}
            except json.JSONDecodeError:
                body = {}
            try:
                path = self.path.rstrip("/")
                if path == "/search":
                    self._send(200, r.search(body.get("query", ""),
                                             body.get("k") or body.get("topn") or 10))
                elif path == "/doc":
                    self._send(200, r.doc(body.get("docid", "")))
                else:
                    self._send(404, {"error": "not found"})
            except Exception as e:  # noqa: BLE001 - report the error to the client
                self._send(500, {"error": f"{type(e).__name__}: {e}"})

        def log_message(self, *args: Any) -> None:
            return

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data-dir", default="bcp_data",
                    help="directory written by browsecomp_plus/prepare_data.py (corpus/ and indexes/)")
    ap.add_argument("--corpus-dir", default="", help="default: <data-dir>/corpus")
    ap.add_argument("--index-glob", default="",
                    help="default: <data-dir>/indexes/qwen3-embedding-8b/*.pkl")
    ap.add_argument("--embed-model", default="Qwen/Qwen3-Embedding-8B")
    ap.add_argument("--device", default=None, help="encoder device (default: cuda if available)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8809)
    ap.add_argument("--url-file", default="", help="write the service URL here once ready")
    ap.add_argument("--snippet-chars", type=int, default=400)
    ap.add_argument("--doc-max-chars", type=int, default=30_000)
    ap.add_argument("--max-k", type=int, default=20)
    a = ap.parse_args()

    t0 = time.time()
    r = Retriever(a.corpus_dir or os.path.join(a.data_dir, "corpus"),
                  a.index_glob or os.path.join(a.data_dir, "indexes", "qwen3-embedding-8b", "*.pkl"),
                  a.embed_model, a.device, a.snippet_chars, a.doc_max_chars, a.max_k)
    server = ThreadingHTTPServer((a.host, a.port), make_handler(r))
    url = f"http://{a.host}:{server.server_address[1]}"
    log(f"ready in {time.time() - t0:.0f} s: {url}")
    if a.url_file:
        tmp = Path(a.url_file + ".tmp")
        tmp.write_text(url + "\n")
        tmp.replace(a.url_file)
    server.serve_forever()


if __name__ == "__main__":
    main()
