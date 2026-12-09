# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Per-model LM request compatibility shims.

The GPT-5.4 family on some hosted endpoints 400s on ``max_tokens`` and requires
``max_completion_tokens`` (the llm client's ``USES_COMPLETION_TOKENS`` encodes the
same fact for the OpenAI-compatible client; that module is not on the harness PYTHONPATH, so
the set is mirrored here with a pattern fallback for future family members).

Usage at every completion call site that sets an output cap:

    from ..utils.lm_compat import token_cap_key
    kwargs[token_cap_key(model)] = cap

litellm returns earlier thinking as ``reasoning_content`` and sends it back under that name,
but vLLM (0.16 and later) reads only ``reasoning`` on incoming assistant messages, so with
``--reasoning-parser`` the earlier thinking never reaches the chat template.
``with_reasoning_field`` adds the copy for self-hosted OpenAI-compatible endpoints.
"""

from __future__ import annotations

# Mirrored from clm/llm/client.py USES_COMPLETION_TOKENS.
_USES_COMPLETION_TOKENS = {
    "gpt-5-4",
    "gpt-5-4-mini",
    "gpt-5-4-nano",
    "gpt-o4-mini",
}


def token_cap_key(model: str) -> str:
    """``"max_completion_tokens"`` for models that reject ``max_tokens``; else ``"max_tokens"``."""
    name = (model or "").split("/")[-1]
    if name in _USES_COMPLETION_TOKENS or name.startswith(("gpt-5", "gpt-o")):
        return "max_completion_tokens"
    return "max_tokens"


def _needs_reasoning(m: dict) -> bool:
    return m.get("role") == "assistant" and bool(m.get("reasoning_content")) and m.get("reasoning") is None


def with_reasoning_field(model: str, api_base: str | None, messages: list[dict]) -> list[dict]:
    """Copy ``reasoning_content`` to ``reasoning`` on assistant messages sent to a
    self-hosted ``openai/`` or ``hosted_vllm/`` endpoint. Returns ``messages`` itself when
    nothing is copied."""
    if not api_base or (model or "").split("/")[0] not in ("openai", "hosted_vllm"):
        return messages
    if not any(map(_needs_reasoning, messages)):
        return messages
    return [dict(m, reasoning=m["reasoning_content"]) if _needs_reasoning(m) else m for m in messages]
