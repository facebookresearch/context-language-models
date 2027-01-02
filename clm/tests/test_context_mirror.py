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

    async def test_edit_elsewhere_keeps_crlf_tool_output(self):
        def text_mode(mirror):  # open(p).read() / open(p, "w").write(s), as in the prompt
            mirror.write_text(mirror.read_text().replace("Old note", "Note"))

        def binary(mirror):  # sed -i
            mirror.write_bytes(mirror.read_bytes().replace(b"Old note", b"Note"))

        for edit in (text_mode, binary):
            with self.subTest(edit.__name__), tempfile.TemporaryDirectory() as directory:
                mirror = Path(directory) / "LIVE_CTX_MAIN.txt"
                env = ContextEnv(
                    paths=Paths(SimpleNamespace(_CTX_FILE=str(mirror))),
                    budget=BudgetController(0), persistent_bash=False,
                )
                self.addCleanup(env.host_mirror.unlink)

                async def run(**_):
                    edit(mirror)
                    return SimpleNamespace(stdout="", stderr="", return_code=0)

                sandbox = SimpleNamespace(
                    upload_file=AsyncMock(side_effect=shutil.copyfile),
                    download_file=AsyncMock(side_effect=shutil.copyfile),
                    exec=run,
                )
                messages = [
                    {"role": "system", "content": "System"},
                    {"role": "user", "content": "Read the CSV."},
                    {"role": "assistant", "content": "", "tool_calls": [{
                        "id": "call_1", "type": "function", "function": {
                            "name": "bash", "arguments": '{"command":"cat table.csv"}'}}]},
                    {"role": "tool", "tool_call_id": "call_1",
                     "content": "name,qty\r\nbook,1\n 50%\r100%\n\n(exit_code=0)"},
                    {"role": "assistant", "content": "Old note"},
                ]
                expected = deepcopy(messages)
                expected[-1]["content"] = "Note"

                result = await env.step("edit the mirror", messages, environment=sandbox)

                self.assertTrue(result.ctx_changed, result.notes)
                self.assertEqual(messages, expected)
