# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import json
import shutil
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import clm_fakes as F

from clm_harness.context_env.env import ContextEnv
from clm_harness.context_env.paths import Paths
from clm_harness.context_utils.context_string import render_editable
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


class MirrorEchoTests(unittest.IsolatedAsyncioTestCase):
    async def _step(self, command, *, enabled=True, empty=False, max_chars=10000,
                    subagents=False, read_fails=False):
        with tempfile.TemporaryDirectory() as directory:
            sandbox = F.LocalSandbox(directory)
            paths = Paths(None)
            env = ContextEnv(paths=paths, budget=BudgetController(0),
                             persistent_bash=False, observation_max_chars=max_chars,
                             subagents=subagents, suppress_mirror_echo=enabled)
            self.addCleanup(env.host_mirror.unlink)
            await env.setup_dirs(sandbox)
            messages = [{"role": "system", "content": "System"},
                        {"role": "user", "content": "Task"}]
            if not empty:
                messages.append({"role": "assistant", "content": "old note\r\n" + "x" * 300})
            before = render_editable(messages)
            if read_fails:
                sandbox.download_file = AsyncMock(side_effect=OSError("read failed"))
            obs = await env.step(command.format(mirror=paths.ctx_file), messages,
                                 environment=sandbox)
            return obs, before, messages

    async def test_exact_stdout_filtered_before_truncation(self):
        obs, mirror, messages = await self._step(
            "cat {mirror}; printf 'diagnostic\n' >&2; exit 7", max_chars=120)
        self.assertEqual(obs.stdout_block,
                         "[unchanged context mirror omitted]\ndiagnostic\n\n(exit_code=7)")
        self.assertEqual(obs.result.stdout, mirror)
        self.assertEqual(obs.result.stderr, "diagnostic\n")
        self.assertEqual(obs.result.return_code, 7)
        self.assertFalse(obs.ctx_changed)
        self.assertEqual(render_editable(messages), mirror)

    async def test_default_off_keeps_exact_echo(self):
        obs, mirror, _ = await self._step("cat {mirror}", enabled=False)
        self.assertEqual(obs.stdout_block, mirror.rstrip() + "\n\n(exit_code=0)")

    async def test_mixed_partial_transformed_and_stderr_outputs_kept(self):
        for command in ("printf 'prefix\n'; cat {mirror}", "cat {mirror}; echo",
                        "head -n 1 {mirror}", "tr 'a-z' 'A-Z' < {mirror}",
                        "cat {mirror} >&2", "printf 'ordinary output\n'"):
            with self.subTest(command=command):
                on, _, _ = await self._step(command)
                off, _, _ = await self._step(command, enabled=False)
                self.assertEqual(on.stdout_block, off.stdout_block)

    async def test_empty_mirror_keeps_no_output(self):
        obs, _, _ = await self._step("cat {mirror}", empty=True)
        self.assertEqual(obs.stdout_block, "(no output)\n\n(exit_code=0)")

    async def test_pre_edit_echo_and_post_edit_echo_kept(self):
        for command in ("cat {mirror}; sed -i 's/old note/new note/' {mirror}",
                        "sed -i 's/old note/new note/' {mirror}; cat {mirror}"):
            with self.subTest(command=command):
                on, _, messages = await self._step(command)
                off, _, _ = await self._step(command, enabled=False)
                self.assertEqual(on.stdout_block, off.stdout_block)
                self.assertTrue(on.ctx_changed)
                self.assertIn("new note", messages[-1]["content"])

    async def test_failed_readback_does_not_filter(self):
        obs, mirror, _ = await self._step("cat {mirror}", read_fails=True)
        self.assertEqual(obs.stdout_block, mirror.rstrip() + "\n\n(exit_code=0)")

    async def test_main_echo_with_subagents_enabled(self):
        obs, mirror, _ = await self._step(
            "cat {mirror}; cp {mirror} /tmp/.live_ctx/SUBCTX_0.txt", subagents=True)
        self.assertEqual(obs.stdout_block,
                         "[unchanged context mirror omitted]\n\n(exit_code=0)")
        self.assertEqual(obs.result.stdout, mirror)

    async def test_clm_agent_kwarg_accepts_true_and_false(self):
        with tempfile.TemporaryDirectory() as directory:
            for setting, expected in (("true", True), ("false", False)):
                agent = F.make_agent(directory, suppress_mirror_echo=setting)
                self.addCleanup(agent._ctx.host_mirror.unlink)
                self.assertEqual(agent._ctx.suppress_mirror_echo, expected)


    async def test_opt_in_reaches_next_request_without_prompt_or_step_changes(self):
        seen = {}
        with tempfile.TemporaryDirectory() as directory:
            for setting in ("true", "false"):
                root = Path(directory) / setting
                agent = F.make_agent(root / "agent", suppress_mirror_echo=setting,
                                     context_budget_tokens=10000)
                sandbox = F.LocalSandbox(root / "sandbox")

                def after_echo(messages):
                    last_tool = next(m for m in reversed(messages) if m["role"] == "tool")
                    seen[setting] = (messages[0]["content"], last_tool["content"])
                    return F.SUBMIT

                await F.run_agent(agent, sandbox, F.ScriptedLLM([
                    "echo payload", "cat /tmp/.live_ctx/LIVE_CTX_MAIN.txt", after_echo]))
                usage = json.loads((root / "agent" / "usage.json").read_text())
                self.assertEqual(usage["n_bash"], 3)
                self.assertEqual(usage["free_ctx_turns"], 0)

        self.assertEqual(seen["true"][0], seen["false"][0])
        self.assertIn("[unchanged context mirror omitted]", seen["true"][1])
        self.assertNotIn("payload", seen["true"][1])
        self.assertIn("payload", seen["false"][1])
