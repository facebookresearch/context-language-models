# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import shutil
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

from clm_harness.context_env.env import ContextEnv
from clm_harness.context_env.paths import Paths
from clm_harness.utils.budget import BudgetController


class ContextMirrorTests(unittest.IsolatedAsyncioTestCase):
    async def test_unmodified_mirror_keeps_crlf_tool_output(self):
        with tempfile.TemporaryDirectory() as directory:
            mirror = Path(directory) / "LIVE_CTX_MAIN.txt"
            paths = Paths(SimpleNamespace(_CTX_FILE=str(mirror)))
            env = ContextEnv(
                paths=paths, budget=BudgetController(0), persistent_bash=False
            )
            self.addCleanup(env.host_mirror.unlink)
            sandbox = SimpleNamespace(
                upload_file=AsyncMock(side_effect=shutil.copyfile),
                download_file=AsyncMock(side_effect=shutil.copyfile),
                exec=AsyncMock(
                    return_value=SimpleNamespace(
                        stdout="/work\n", stderr="", return_code=0
                    )
                ),
            )
            messages = [
                {"role": "system", "content": "System"},
                {"role": "user", "content": "Read the CSV."},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "bash",
                                "arguments": '{"command":"cat table.csv"}',
                            },
                        },
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_1",
                    "content": "name,qty\r\nbook,1\n\n(exit_code=0)",
                },
            ]
            original = deepcopy(messages)

            result = await env.step("pwd", messages, environment=sandbox)

            self.assertIn(b"name,qty\r\nbook,1", mirror.read_bytes())
            self.assertFalse(result.ctx_changed, result.notes)
            self.assertEqual(messages, original)
