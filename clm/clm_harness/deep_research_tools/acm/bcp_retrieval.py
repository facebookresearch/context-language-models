# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""BrowseComp-Plus retrieval for a bash-only agent.

The agent reaches the corpus through two shell commands, ``bcp_search`` and
``bcp_get_document`` (see ``bin/``). They are thin clients of a loopback HTTP
sidecar run by this module inside the runner process. The sidecar keeps the
per-episode set of documents already shown, so a document returned again gets a
short preview plus a pointer to ``get_document``.

Output format (matches the BrowseComp-Plus tool results of the ACM code base,
MIT licence, github.com/lixiaochuan2020/agentic-context-management,
``src/runner.py``: ``_execute_bcp_search`` / ``_execute_get_document``):

* search: top ``K`` = 10 hits, each ``[i] docid=<id> score=<s.ss>\\n<text>``,
  joined by blank lines. A document not shown before gets a 512-token preview;
  one already shown gets a 128-token preview plus ``HINT_SEEN``.
* get_document: ``docid=<id>\\n\\n<text>``, capped at 8192 tokens with a
  truncation marker.

Token caps use the ``Qwen/Qwen3-0.6B`` tokenizer. Document text is cut to
60,000 characters before tokenizing (well above 8192 tokens, so the caps are
still reached exactly).

Search service contract (any BrowseComp-Plus retrieval server that offers it):

    POST <url>/search {"query": str, "k": int}
         -> {"results": [{"docid": str, "score": float, "snippet": str, ...}]}
    POST <url>/doc    {"docid": str}
         -> {"docid": str, "text": str}
"""
from __future__ import annotations

import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import requests

logger = logging.getLogger(__name__)

K = 10
SNIPPET_NEW_TOKENS = 512
SNIPPET_SEEN_TOKENS = 128
GET_DOCUMENT_MAX_TOKENS = 8192
MAX_DOC_CHARS = 60_000
PREVIEW_TOKENIZER = "Qwen/Qwen3-0.6B"

HINT_SEEN = (
    "\n[seen earlier; this preview is truncated. Call get_document(docid) "
    "for the full text if needed.]"
)


class _Tokenizer:
    """encode/decode over a Hugging Face tokenizer (transformers if installed,
    else the ``tokenizers`` package)."""

    def __init__(self, name_or_path: str) -> None:
        try:
            from transformers import AutoTokenizer
            hf = AutoTokenizer.from_pretrained(name_or_path)
            self.encode = lambda t: hf.encode(t, add_special_tokens=False)
            self.decode = lambda ids: hf.decode(ids, skip_special_tokens=True)
        except ImportError:
            from tokenizers import Tokenizer
            tok = (Tokenizer.from_file(name_or_path) if name_or_path.endswith(".json")
                   else Tokenizer.from_pretrained(name_or_path))
            self.encode = lambda t: tok.encode(t, add_special_tokens=False).ids
            self.decode = lambda ids: tok.decode(ids, skip_special_tokens=True)


class HttpSearcher:
    """Client for the search service; full text of each hit is fetched via /doc."""

    def __init__(self, server_url: str, timeout: float = 20.0, max_workers: int = 4) -> None:
        self.server_url = server_url.rstrip("/")
        self.timeout = timeout
        self.max_workers = max_workers
        self._doc_cache: dict[str, str] = {}

    def _post(self, path: str, payload: dict, retries: int = 4) -> dict:
        last: Exception | None = None
        for attempt in range(1, retries + 1):
            try:
                r = requests.post(f"{self.server_url}{path}", json=payload,
                                  timeout=self.timeout, headers={"Connection": "close"})
                r.raise_for_status()
                return r.json()
            except Exception as e:  # noqa: BLE001
                last = e
                if attempt < retries:
                    time.sleep(min(4.0, 0.5 * (2 ** (attempt - 1))))
        raise last  # type: ignore[misc]

    def _fetch_text(self, docid: str) -> str:
        docid = str(docid)
        if docid in self._doc_cache:
            return self._doc_cache[docid]
        try:
            body = self._post("/doc", {"docid": docid})
            text = (body.get("text") or "")[:MAX_DOC_CHARS]
        except Exception as e:  # noqa: BLE001
            logger.warning("get_document(%s) failed: %s", docid, e)
            text = ""
        self._doc_cache[docid] = text
        return text

    def search(self, query: str, k: int = K) -> list[dict]:
        hits = (self._post("/search", {"query": query, "k": k}).get("results") or [])[:k]
        missing = [str(h["docid"]) for h in hits if str(h["docid"]) not in self._doc_cache]
        if missing:
            with ThreadPoolExecutor(max_workers=self.max_workers) as ex:
                list(ex.map(self._fetch_text, missing))
        return [{"docid": str(h["docid"]),
                 "text": self._doc_cache.get(str(h["docid"])) or h.get("snippet") or "",
                 "score": h.get("score", 0.0)} for h in hits]

    def get_document(self, docid: str) -> dict | None:
        text = self._fetch_text(docid)
        return {"docid": str(docid), "text": text} if text else None


class BcpToolService:
    """Per-process retrieval sidecar; ``reset()`` starts a new episode."""

    def __init__(self, server_url: str, tokenizer: str = PREVIEW_TOKENIZER) -> None:
        self.searcher = HttpSearcher(server_url)
        self.tok = _Tokenizer(tokenizer)
        self.visited: set[str] = set()
        self.retrieved: set[str] = set()
        self.n_search = 0
        self.n_get_document = 0
        self._lock = threading.Lock()
        self._httpd: ThreadingHTTPServer | None = None
        self.url = ""

    def reset(self) -> None:
        with self._lock:
            self.visited, self.retrieved = set(), set()
            self.n_search = self.n_get_document = 0

    def _cap(self, text: str, n: int) -> tuple[str, bool]:
        ids = self.tok.encode(text)
        if len(ids) > n:
            return self.tok.decode(ids[:n]), True
        return text, False

    def search(self, query: str) -> str:
        if not query:
            return "Error: missing required parameter 'query'."
        with self._lock:
            self.n_search += 1
            parts = []
            for i, hit in enumerate(self.searcher.search(query, k=K), 1):
                docid = hit["docid"]
                seen = docid in self.visited
                text, _ = self._cap(hit.get("text", ""),
                                    SNIPPET_SEEN_TOKENS if seen else SNIPPET_NEW_TOKENS)
                hint = HINT_SEEN if seen else ""
                parts.append(f"[{i}] docid={docid} score={hit.get('score', 0):.2f}\n{text}{hint}")
                self.visited.add(docid)
                self.retrieved.add(docid)
            return "\n\n".join(parts) if parts else "No results found."

    def get_document(self, docid: str) -> str:
        if not docid:
            return "Error: missing required parameter 'docid'."
        with self._lock:
            self.n_get_document += 1
            doc = self.searcher.get_document(docid)
            self.retrieved.add(str(docid))
            if doc is None:
                return json.dumps({"error": f"Document with docid '{docid}' not found"})
            text, cut = self._cap(doc["text"], GET_DOCUMENT_MAX_TOKENS)
            if cut:
                text += f"\n\n[... document truncated to {GET_DOCUMENT_MAX_TOKENS} tokens ...]"
            self.visited.add(str(docid))
            return f"docid={doc['docid']}\n\n{text}"

    def serve(self) -> str:
        """Start the loopback HTTP surface used by ``bin/bcp_*``; returns its URL."""
        svc = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):  # noqa: A003
                pass

            def do_POST(self):  # noqa: N802
                n = int(self.headers.get("Content-Length") or 0)
                try:
                    payload = json.loads(self.rfile.read(n) or b"{}")
                except Exception:  # noqa: BLE001
                    payload = {}
                try:
                    if self.path == "/search":
                        body = svc.search(str(payload.get("query") or "").strip())
                    elif self.path == "/doc":
                        body = svc.get_document(str(payload.get("docid") or "").strip())
                    else:
                        body = f"Error: unknown endpoint {self.path}"
                except Exception as e:  # noqa: BLE001
                    body = f"Error: retrieval failed ({type(e).__name__}: {e})"
                data = body.encode("utf-8", "replace")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self._httpd.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self._httpd.server_address[1]}"
        return self.url
