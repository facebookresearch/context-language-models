# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Model-free tests for the BrowseComp-Plus runner files
(clm/clm_harness/deep_research_tools: browsecomp_plus/ and acm/).

From the repository root:
    PYTHONPATH=clm python -m unittest discover -s clm/tests -v
"""

import asyncio
import base64
import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import yaml

ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = ROOT / "clm" / "clm_harness" / "deep_research_tools"
sys.path.insert(0, str(TOOLS_DIR / "browsecomp_plus"))
sys.path.insert(1, str(TOOLS_DIR / "acm"))

import bcp_brief  # noqa: E402
import prepare_data  # noqa: E402
import run_bcp_clm  # noqa: E402

HAS_REQUESTS = importlib.util.find_spec("requests") is not None


class ConfigTests(unittest.TestCase):
    def test_runner_settings_match_bcp_yaml(self):
        cfg = yaml.safe_load((ROOT / "clm/clm_harness/configs/bcp.yaml").read_text())
        kw = run_bcp_clm.PAPER_AGENT_KWARGS
        for key, value in cfg["agent_kwargs"].items():
            if key in ("cost_metric", "flops_model_key"):
                continue  # the runner turns FLOPs accounting off (emit_ctx_trajectory=False)
            self.assertIn(key, kw)
            self.assertEqual(str(kw[key]), str(value), key)
        self.assertEqual(kw["allow_edit_growth"], cfg["env"]["CLM_EDIT_GATE"])
        self.assertEqual(kw["lm_call_cap"], 2 * kw["max_steps"] + 24)


class BriefTests(unittest.TestCase):
    def test_brief_and_answer(self):
        brief = bcp_brief.build_brief("/w/answer.txt", "  Who?  ")
        self.assertTrue(brief.endswith("Question: Who?\n"))
        self.assertIn("`/w/answer.txt`", brief)
        self.assertIn(bcp_brief.SUBMIT_MARKER, brief)
        self.assertNotIn("<ANSWER_PATH>", brief)
        text = "Exact Answer: first\nExplanation: x\nExact Answer: **1988-96**\nConfidence: 80%"
        self.assertEqual(bcp_brief.extract_final_answer(text), "1988-96")
        self.assertEqual(bcp_brief.extract_final_answer("no answer"), "")


class DecryptTests(unittest.TestCase):
    def test_roundtrip(self):
        plain = "Which years did this author work as a probation officer? 1988-96"
        data = plain.encode("utf-8")
        key = hashlib.sha256(prepare_data.CANARY.encode("utf-8")).digest()
        key = (key * (len(data) // len(key) + 1))[: len(data)]
        cipher = base64.b64encode(bytes(a ^ b for a, b in zip(data, key))).decode()
        self.assertEqual(prepare_data.decrypt(cipher), plain)


@unittest.skipUnless(HAS_REQUESTS, "bcp_retrieval needs requests")
class ResumeTests(unittest.TestCase):
    def test_rerun_skips_finished_questions_but_not_crashed_ones(self):
        import bcp_retrieval

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            for qid, status in (("1", "complete"), ("2", "error"), ("3", "context_overflow")):
                run_bcp_clm.write_result({"query_id": qid, "status": status, "response": ""}, out)
            (out / "results/strict/run_4.json").write_text('{"query_id": "4", "sta')  # killed
            (out / "q.json").write_text(json.dumps([{"id": str(i)} for i in range(1, 6)]))
            ran = []

            async def run_question(q, **_):
                ran.append(q["id"])
                return {"query_id": q["id"], "status": "complete", "response": "r",
                        "num_turns": 1, "final_answer": ""}

            args = SimpleNamespace(out=tmp, work_root="", ctx_root="", shard=0, num_shards=1,
                                   budget_tokenizer="", questions=str(out / "q.json"),
                                   qid_file="", limit=0, search_url="", force=False)
            with mock.patch.object(run_bcp_clm, "run_question", run_question), \
                    mock.patch.object(run_bcp_clm, "relocate_mirror"), \
                    mock.patch.object(bcp_retrieval, "BcpToolService"):
                asyncio.run(run_bcp_clm.amain(args))
                self.assertEqual(ran, ["2", "4", "5"])
                asyncio.run(run_bcp_clm.amain(args))
                self.assertEqual(ran, ["2", "4", "5"])
            self.assertEqual(json.loads((out / "results/strict/run_2.json").read_text())["status"],
                             "complete")

    def test_rerun_starts_without_files_of_the_crashed_attempt(self):
        found = []

        class Agent:
            lm_call_cap, n_lm_calls, hit_lm_call_cap = 224, 1, False

            def __init__(self, logs_dir):
                self.logs_dir = logs_dir

            async def setup(self, _env):
                pass

            async def run(self, _brief, env, ctx):
                found.extend([*env.workdir.iterdir(), *self.logs_dir.iterdir()])
                ctx.n_input_tokens = ctx.n_output_tokens = 0

        service = SimpleNamespace(reset=lambda: None, url="", retrieved=set(),
                                  n_search=0, n_get_document=0)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
                run_bcp_clm, "make_agent", lambda logs_dir, **_: Agent(logs_dir)):
            for name in ("work/q1/work/answer.txt", "work/q1/work/notes.txt",
                         "traj/1/context_snapshots/turn-0040.json"):
                (Path(tmp) / name).parent.mkdir(parents=True, exist_ok=True)
                (Path(tmp) / name).write_text("{}")
            args = SimpleNamespace(out=tmp, model="openai/m", endpoint="", budget_tokenizer="")
            asyncio.run(run_bcp_clm.run_question(
                {"id": "1", "question": "q", "answer": "a"}, args=args, service=service,
                work_root=Path(tmp) / "work"))
        self.assertEqual(found, [])


class _WordTokenizer:
    """One token per whitespace-separated word."""

    def __init__(self, _name):
        self.encode = lambda t: t.split()
        self.decode = lambda ids: " ".join(ids)


@unittest.skipUnless(HAS_REQUESTS, "requests is not installed")
class RetrievalFormatTests(unittest.TestCase):
    DOCS = {"1": " ".join(f"a{i}" for i in range(600)), "2": "short doc",
            "3": " ".join(f"c{i}" for i in range(9000))}

    @classmethod
    def setUpClass(cls):
        docs = cls.DOCS

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/search":
                    out = {"results": [{"docid": d, "score": 0.5, "snippet": ""} for d in docs]}
                else:
                    out = {"docid": body["docid"], "text": docs.get(body["docid"], "")}
                data = json.dumps(out).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def test_previews_and_document_cap(self):
        import bcp_retrieval as R

        with mock.patch.object(R, "_Tokenizer", _WordTokenizer):
            svc = R.BcpToolService(self.url)
        # The stub listens on the loopback interface; keep any HTTP proxy out of the way.
        no_proxy = {"no_proxy": "127.0.0.1", "NO_PROXY": "127.0.0.1"}
        with mock.patch.dict("os.environ", no_proxy):
            self._check(svc, R)

    def _check(self, svc, R):
        first = svc.search("q")
        hits = first.split("\n\n")
        self.assertEqual(len(hits), 3)
        self.assertTrue(hits[0].startswith("[1] docid=1 score=0.50\n"))
        self.assertEqual(len(hits[0].split("\n", 1)[1].split()), R.SNIPPET_NEW_TOKENS)
        self.assertNotIn("seen earlier", first)
        second = svc.search("q")
        self.assertEqual(second.count("[seen earlier;"), 3)
        preview = second.split("\n\n")[0].split("\n")[1]
        self.assertEqual(len(preview.split()), R.SNIPPET_SEEN_TOKENS)
        doc = svc.get_document("3")
        self.assertTrue(doc.startswith("docid=3\n\n"))
        self.assertIn(f"[... document truncated to {R.GET_DOCUMENT_MAX_TOKENS} tokens ...]", doc)
        self.assertEqual(svc.n_search, 2)
        self.assertEqual(svc.n_get_document, 1)
        self.assertIn("not found", svc.get_document("404"))
        svc.reset()
        self.assertNotIn("seen earlier", svc.search("q"))


@unittest.skipUnless(HAS_REQUESTS, "grade_bcp needs requests")
class VerdictTests(unittest.TestCase):
    def test_reads_the_final_answer_only(self):
        import grade_bcp
        pv = grade_bcp.parse_verdict
        self.assertIs(pv("extracted_final_answer: A\nreasoning: same\ncorrect: yes\nconfidence: 90"), True)
        self.assertIs(pv("**correct:** No"), False)
        # a draft verdict inside the thinking does not count
        self.assertIs(pv("<think>maybe correct: yes</think>\ncorrect: no"), False)
        self.assertIsNone(pv("<think>correct: yes, still thinking"))
        # untagged thinking: the last verdict line counts, not a phrase earlier in the text
        self.assertIs(pv("so it is correct: yes?\nwait\n    *   correct: no\n"), False)
        self.assertIsNone(pv("no verdict here"))


class CliOptionsTests(unittest.TestCase):
    def test_run_bcp_help_lists_opt_in_vars(self):
        script = TOOLS_DIR / "browsecomp_plus" / "run_bcp.sh"
        res = subprocess.run(
            ["bash", str(script), "--help"], capture_output=True, text=True, check=True
        )
        for name in ("EXACT_BUDGET_COUNTING", "CHAT_TEMPLATE", "PRESERVE_THINKING"):
            self.assertIn(name, res.stdout)

    def test_cli_defaults_off_and_opt_in_flags(self):
        base = [
            "run_bcp_clm.py", "--endpoint", "http://127.0.0.1:8000/v1",
            "--model", "openai/m", "--search-url", "http://127.0.0.1:8809",
            "--questions", "q.json", "--out", "out",
        ]
        with mock.patch.object(run_bcp_clm, "amain", new_callable=mock.AsyncMock) as fake_amain:
            with mock.patch.object(sys, "argv", base):
                run_bcp_clm.main()
            args = fake_amain.call_args[0][0]
            self.assertFalse(args.exact_budget_counting)
            self.assertEqual(args.budget_chat_template, "")
            self.assertFalse(args.preserve_thinking)

            with mock.patch.object(
                sys,
                "argv",
                base + [
                    "--exact-budget-counting",
                    "--budget-chat-template", "/tmp/t.jinja",
                    "--preserve-thinking",
                ],
            ):
                run_bcp_clm.main()
            args = fake_amain.call_args[0][0]
            self.assertTrue(args.exact_budget_counting)
            self.assertEqual(args.budget_chat_template, "/tmp/t.jinja")
            self.assertTrue(args.preserve_thinking)


if __name__ == "__main__":
    unittest.main()
