# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""A scripted default run (sub-agents off) must reproduce the recorded output digests.

The digests were taken from the harness before sub-agents were added, and retaken when
context edits began to keep untouched messages structured. ``usage.json`` and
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
    "context_snapshots/turn-0000.json": "5d29f0fcc0eeba5f",
    "context_snapshots/turn-0001.json": "08460d16b9e8f235",
    "context_snapshots/turn-0002.json": "38c65c07b8b39f56",
    "context_snapshots/turn-0003.json": "57e45f370f63bb78",
    "context_snapshots/turn-0004.json": "ea2ebd5afda8c575",
    "context_snapshots/turn-0005.json": "6c54e0f851e40dcb",
    "context_snapshots/turn-0006.json": "8b4de13763323d7e",
    "context_snapshots/turn-0007.json": "5ee614e43314cc7f",
    "context_snapshots/turn-0008.json": "e1fbfb5a5a430cef",
    "context_snapshots/turn-0009.json": "d409aa696f189e49",
    "timing.json": "5b760e27e6ee497a",
    "trajectory.ctx.json": "5b62ad7c33171f52",
    "trajectory.json": "8506750f19c80a95",
    "usage.json": "c77e335db85e0fa7",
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
