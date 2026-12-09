# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Earlier reasoning is sent to self-hosted endpoints under ``reasoning`` as well."""

from __future__ import annotations

import asyncio
import shutil
import tempfile
import unittest
from pathlib import Path

import clm_fakes as F
from test_golden_off_trace import DIGESTS, MAIN_SCRIPT, digest

from clm_harness.utils.lm_compat import with_reasoning_field

BASE = "http://127.0.0.1:8000/v1"


class Recorder:
    """Wraps a ScriptedLLM, records each request's messages, and optionally adds
    ``reasoning_content`` to every reply as litellm does for a reasoning parser."""

    def __init__(self, llm, reasoning: bool) -> None:
        self.llm, self.reasoning, self.requests = llm, reasoning, []

    def __call__(self, **kwargs):
        self.requests.append([dict(m) for m in kwargs["messages"]])
        response = self.llm(**kwargs)
        if self.reasoning:
            data = response.choices[0].message._data
            data["reasoning_content"] = f"thinking {len(self.requests)}"
        return response


def run(tmp: Path, llm, **kwargs) -> Path:
    logs = tmp / "agent"
    asyncio.run(F.run_agent(F.make_agent(logs, **kwargs), F.LocalSandbox(tmp / "sandbox"), llm))
    return logs


class WithReasoningFieldTest(unittest.TestCase):
    MSGS = [{"role": "user", "content": "q"},
            {"role": "assistant", "content": "a", "reasoning_content": "r"},
            {"role": "assistant", "content": "b", "reasoning_content": "s", "reasoning": "t"},
            {"role": "assistant", "content": "c", "reasoning_content": None}]

    def test_copies_for_self_hosted_endpoints(self) -> None:
        for model in ("openai/qwen36-27b", "hosted_vllm/qwen36-27b"):
            out = with_reasoning_field(model, BASE, self.MSGS)
            self.assertEqual([m.get("reasoning") for m in out], [None, "r", "t", None])
            self.assertNotIn("reasoning", self.MSGS[1])

    def test_unchanged_otherwise(self) -> None:
        for model, base in (("openai/qwen36-27b", None), ("anthropic/claude", BASE),
                            ("deepseek/deepseek-reasoner", BASE)):
            self.assertIs(with_reasoning_field(model, base, self.MSGS), self.MSGS)
        plain = [m for m in self.MSGS if m.get("reasoning_content") is None]
        self.assertIs(with_reasoning_field("openai/qwen36-27b", BASE, plain), plain)


class RequestLevelTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="clm_lm_compat_"))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_reasoning_sent_back_and_not_stored(self) -> None:
        rec = Recorder(F.ScriptedLLM(["echo one", None, "echo two", F.SUBMIT]), reasoning=True)
        logs = run(self.tmp, rec, api_base=BASE)
        last = [m for m in rec.requests[-1] if m["role"] == "assistant"]
        self.assertEqual(len(last), 3)
        for m in last:
            self.assertEqual(m["reasoning"], m["reasoning_content"])
        self.assertNotIn('"reasoning":', (logs / "trajectory.json").read_text())

    def test_default_run_unchanged(self) -> None:
        # Same scripted run as the golden test, with an api_base: identical outputs and no
        # ``reasoning`` field in any request.
        rec = Recorder(F.ScriptedLLM(MAIN_SCRIPT), reasoning=False)
        logs = run(self.tmp, rec, api_base=BASE)
        got = {p.relative_to(logs).as_posix(): digest(p) for p in logs.rglob("*.json")
               if p.name != "resume_manifest.json"}
        self.assertEqual(got, DIGESTS)
        self.assertTrue(rec.requests)
        self.assertFalse(any("reasoning" in m for r in rec.requests for m in r))


if __name__ == "__main__":
    unittest.main()
