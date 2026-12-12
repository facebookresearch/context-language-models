# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Model-free tests for opt-in exact chat-template token counting in ``tokens.py`` and ``budget.py``."""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from clm_harness.utils import tokens as tk
from clm_harness.utils.budget import BudgetController


class _FakeHFTokenizer:
    """Minimal ``AutoTokenizer`` stub implementing ``encode``, ``decode``, and ``apply_chat_template``."""

    def __init__(self, chat_template: str = "preserve_thinking") -> None:
        self.chat_template = chat_template

    def encode(self, text: str, add_special_tokens: bool = False) -> list[str]:  # noqa: ARG002
        return text.split()

    def decode(self, ids: list[str], skip_special_tokens: bool = True) -> str:  # noqa: ARG002
        return " ".join(ids)

    def apply_chat_template(
        self,
        messages: list[dict],
        *,
        tools: list[dict] | None = None,
        add_generation_prompt: bool = True,  # noqa: ARG002
        enable_thinking: bool = True,  # noqa: ARG002
        preserve_thinking: bool = False,
        tokenize: bool = False,  # noqa: ARG002
    ) -> str:
        last_user = max(
            (i for i, m in enumerate(messages) if m.get("role") == "user"),
            default=-1,
        )
        parts = [f"TOOL:{t['function']['name']}" for t in (tools or [])]
        for i, m in enumerate(messages):
            content = m.get("content") or ""
            if m.get("role") == "assistant" and "</think>" in content:
                if not preserve_thinking and i <= last_user:
                    content = content.split("</think>", 1)[1]
            parts.append(f"{m.get('role')}: {content}")
            for tc in m.get("tool_calls") or []:
                args = tc["function"]["arguments"]
                if not isinstance(args, dict):
                    raise TypeError("tool_call arguments must be a mapping")
                parts.append(f"CALL:{tc['function']['name']}:{args.get('command', '')}")
        return " ".join(parts)


class ExactTokenCountingTests(unittest.TestCase):
    def setUp(self) -> None:
        self._saved = (
            tk._ENCODER,
            tk._ENCODER_NAME,
            tk._HF_TOKENIZER,
            tk._ENABLE_THINKING,
            tk._PRESERVE_THINKING,
        )
        self.tmp = Path(tempfile.mkdtemp(prefix="clm_tokens_"))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def tearDown(self) -> None:
        (
            tk._ENCODER,
            tk._ENCODER_NAME,
            tk._HF_TOKENIZER,
            tk._ENABLE_THINKING,
            tk._PRESERVE_THINKING,
        ) = self._saved

    def _patch_transformers(self, fake_tok: _FakeHFTokenizer):
        fake_cls = mock.MagicMock()
        fake_cls.from_pretrained.return_value = fake_tok
        return mock.patch.dict(sys.modules, {"transformers": SimpleNamespace(AutoTokenizer=fake_cls)})

    def test_default_render_chat_template_is_off(self) -> None:
        with self._patch_transformers(_FakeHFTokenizer()):
            name = tk.set_hf_tokenizer("dummy/model")
        self.assertEqual(name, "hf:dummy/model")
        self.assertFalse(tk.is_exact_prompt_counter())

    def test_exact_rendered_counting_and_preserve_thinking_toggle(self) -> None:
        msgs = [
            {"role": "user", "content": "find x"},
            {
                "role": "assistant",
                "content": "<think> one two three four five six </think> ok",
                "tool_calls": [
                    {"function": {"name": "bash", "arguments": json.dumps({"command": "echo hi"})}}
                ],
            },
            {"role": "tool", "content": "hi"},
            {"role": "user", "content": "CONTEXT BUDGET NUDGE: tidy soon"},
        ]

        with self._patch_transformers(_FakeHFTokenizer()):
            name_strip = tk.set_hf_tokenizer(
                "dummy/model", render_chat_template=True, preserve_thinking=False
            )
            self.assertEqual(name_strip, "hf_chat:dummy/model")
            self.assertTrue(tk.is_exact_prompt_counter())
            n_strip, method_strip = tk.count_tokens(msgs)
            self.assertEqual(method_strip, name_strip)

            tk.set_hf_tokenizer(
                "dummy/model", render_chat_template=True, preserve_thinking=True
            )
            n_keep, _ = tk.count_tokens(msgs)
        self.assertGreater(n_keep, n_strip)

    def test_warns_when_template_lacks_preserve_thinking(self) -> None:
        tpl_path = self.tmp / "no_pt.jinja"
        tpl_path.write_text("{% for m in messages %}{{ m.content }}{% endfor %}", encoding="utf-8")
        with self._patch_transformers(_FakeHFTokenizer()), self.assertLogs(
            tk.logger, level="WARNING"
        ) as cm:
            tk.set_hf_tokenizer("dummy/model", chat_template=str(tpl_path), preserve_thinking=True)
        self.assertTrue(any("preserve_thinking" in m for m in cm.output))

    def test_budget_controller_exact_mode_skips_ratio_and_caps_candidate(self) -> None:
        with self._patch_transformers(_FakeHFTokenizer()):
            tk.set_hf_tokenizer("dummy/model", render_chat_template=True, preserve_thinking=True)
            b = BudgetController(budget_tokens=300, reserve_tokens=20)
            b.tok_ratio = 1.5
            msgs = [{"role": "user", "content": " ".join(f"u{i}" for i in range(50))}]
            self.assertEqual(b.count(msgs), tk.count_tokens(msgs)[0])
            b.calibrate({"usage": {"prompt_tokens": 999}}, msgs)
            self.assertEqual(b.tok_ratio, 1.0)

            small = " ".join(f"s{i}" for i in range(10))
            self.assertEqual(b.cap_newest_output(msgs, small), small)

            huge = " ".join(f"h{i}" for i in range(500))
            capped = b.cap_newest_output(msgs, huge)
            self.assertIn("elided to respect the", capped)
            self.assertLessEqual(
                b.count(msgs + [{"role": "tool", "content": capped}]),
                b.strict_target,
            )


if __name__ == "__main__":
    unittest.main()
