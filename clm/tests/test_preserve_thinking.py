# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""``ClmAgent`` forwards ``preserve_thinking`` in ``chat_template_kwargs`` only when opted in."""

from __future__ import annotations

import asyncio
import shutil
import tempfile
import unittest
from pathlib import Path

import clm_fakes as F
from test_golden_off_trace import DIGESTS, MAIN_SCRIPT, digest


class _KwargsRecorder:
    def __init__(self, llm) -> None:
        self.llm = llm
        self.kwargs_list: list[dict] = []

    def __call__(self, **kwargs):
        self.kwargs_list.append(dict(kwargs))
        return self.llm(**kwargs)


class PreserveThinkingTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="clm_preserve_thinking_"))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def _run(self, llm, **kwargs) -> Path:
        logs = self.tmp / "agent"
        asyncio.run(
            F.run_agent(F.make_agent(logs, **kwargs), F.LocalSandbox(self.tmp / "sandbox"), llm)
        )
        return logs

    def test_default_off_matches_golden_and_omits_preserve_thinking(self) -> None:
        rec = _KwargsRecorder(F.ScriptedLLM(MAIN_SCRIPT))
        logs = self._run(rec)
        got = {
            p.relative_to(logs).as_posix(): digest(p)
            for p in logs.rglob("*.json")
            if p.name != "resume_manifest.json"
        }
        self.assertEqual(got, DIGESTS)
        self.assertTrue(rec.kwargs_list)
        for kw in rec.kwargs_list:
            self.assertEqual(
                kw["extra_body"]["chat_template_kwargs"], {"enable_thinking": True}
            )

    def test_opt_in_forwards_preserve_thinking(self) -> None:
        rec = _KwargsRecorder(F.ScriptedLLM(["echo hi", F.SUBMIT]))
        self._run(rec, preserve_thinking=True)
        self.assertTrue(rec.kwargs_list)
        for kw in rec.kwargs_list:
            self.assertEqual(
                kw["extra_body"]["chat_template_kwargs"],
                {"enable_thinking": True, "preserve_thinking": True},
            )


if __name__ == "__main__":
    unittest.main()
