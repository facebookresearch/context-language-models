# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""A scripted default run (sub-agents off) must reproduce the recorded output digests.

The digests were taken from the harness before sub-agents were added. ``usage.json`` and
``timing.json`` are compared after dropping ``code_fingerprint`` and wall-clock fields.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import clm_fakes as F

DIGESTS = {
    "context_snapshots/turn-0000.json": "13121d63276d28bd",
    "context_snapshots/turn-0001.json": "c8b1f0610691e977",
    "context_snapshots/turn-0002.json": "d6c4e827cf256d48",
    "context_snapshots/turn-0003.json": "c1172bdd134b2246",
    "context_snapshots/turn-0004.json": "cbd86857f4635577",
    "context_snapshots/turn-0005.json": "0de69650e32d391d",
    "context_snapshots/turn-0006.json": "27cdf8ed88343b80",
    "context_snapshots/turn-0007.json": "f527fcb3c46d154b",
    "context_snapshots/turn-0008.json": "57f16fbc1fd65c4f",
    "context_snapshots/turn-0009.json": "05d7bb4bd49a4d7d",
    "timing.json": "5f724efdac6c6669",
    "trajectory.ctx.json": "8e370fcee50194cf",
    "trajectory.json": "16591c29ffd79f78",
    "usage.json": "a6fbe6f33071aba3",
}

MAIN_SCRIPT = [
    "mkdir -p /tmp/work && cd /tmp/work && printf 'alpha\\nbeta\\n' > notes.txt && cat notes.txt",
    {"content": "THOUGHT: thinking out loud without a tool call."},
    "seq 1 300",
    "python3 - <<'PY'\n"
    "import re; p='/tmp/.live_ctx/LIVE_CTX_MAIN.txt'; s=open(p).read()\n"
    "s=re.sub(r'\\n1\\n2\\n3\\n(?:\\d+\\n)*300\\n', '\\n[seq output dropped: 1..300]\\n', s)\n"
    "open(p,'w').write(s)\n"
    "PY",
    "sed -i 's/no-such-text/x/' /tmp/.live_ctx/LIVE_CTX_MAIN.txt",
    "pwd && wc -l < notes.txt && echo ready > /tmp/work/out.txt",
    "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT extra",
    F.SUBMIT,
]


def _normalized(x):
    if isinstance(x, dict):
        return {k: 0 if k in ("llm_s", "bash_s") else _normalized(v)
                for k, v in x.items() if k != "code_fingerprint"}
    return [_normalized(v) for v in x] if isinstance(x, list) else x


def digest(path: Path) -> str:
    data = path.read_bytes()
    if path.name in ("usage.json", "timing.json"):
        data = json.dumps(_normalized(json.loads(data)), sort_keys=True).encode()
    return hashlib.sha256(data).hexdigest()[:16]


class DefaultOffTraceTest(unittest.TestCase):
    def test_matches_recorded_digests(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="clm_golden_"))
        self.addCleanup(shutil.rmtree, tmp, True)
        logs = tmp / "agent"
        asyncio.run(F.run_agent(F.make_agent(logs), F.LocalSandbox(tmp / "sandbox"),
                                F.ScriptedLLM(MAIN_SCRIPT)))
        got = {p.relative_to(logs).as_posix(): digest(p) for p in logs.rglob("*.json")
               if p.name != "resume_manifest.json"}
        self.assertEqual(got, DIGESTS)
        tools = json.loads((logs / "trajectory.json").read_text())
        text = "\n".join(str(m.get("content")) for m in tools)
        for needle in ("edit applied", "NO change", "submit ignored", "(No tool call"):
            self.assertIn(needle, text)


if __name__ == "__main__":
    unittest.main()
