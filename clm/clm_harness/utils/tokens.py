# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Token counting, per-turn snapshots, and cache-friendly truncation.

All harness code that needs to know "how big is my context right now?" goes
through :func:`count_tokens` (exact tiktoken, falling back to a chars/4 estimate
when tiktoken is unavailable offline). :func:`record` persists the full retained
context each turn so a run can be replayed / graded turn-by-turn.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_SNAPSHOT_DIRNAME = "context_snapshots"

_ENCODER: Any = None
_ENCODER_NAME: str | None = None
_HF_TOKENIZER: Any = None
_CHAT_TEMPLATE_PATH: str = ""
_CHAT_TEMPLATE_KWARGS: dict[str, Any] = {}


def _normalize_tool_args(messages: list[Any]) -> list[dict[str, Any]]:
    """Parse JSON-string ``tool_calls[*].function.arguments`` to dicts for chat templates."""
    out: list[dict[str, Any]] = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        if not m.get("tool_calls"):
            out.append(m)
            continue
        tcs = []
        for tc in m["tool_calls"]:
            fn = tc.get("function") if isinstance(tc, dict) else None
            if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
                try:
                    fn = {**fn, "arguments": json.loads(fn["arguments"])}
                    tc = {**tc, "function": fn}
                except Exception:
                    pass
            tcs.append(tc)
        out.append({**m, "tool_calls": tcs})
    return out


def set_hf_tokenizer(
    name_or_path: str,
    *,
    render_chat_template: bool = False,
    chat_template: str | None = None,
) -> str:
    """Use a Hugging Face tokenizer for budget counting.

    By default replaces only the encoder (raw message text + ``tok_ratio``
    calibration). When ``render_chat_template=True`` (or ``chat_template`` is
    provided), :func:`count_tokens` renders full conversations with
    ``AutoTokenizer.apply_chat_template`` + ``BASH_TOOL`` for exact prompt
    token counts.
    """
    global _ENCODER, _ENCODER_NAME, _HF_TOKENIZER, _CHAT_TEMPLATE_PATH

    want_template = bool(render_chat_template or (chat_template or "").strip())
    hf_tok = None
    try:
        from transformers import AutoTokenizer

        hf_tok = AutoTokenizer.from_pretrained(name_or_path)
        enc = lambda t: hf_tok.encode(t, add_special_tokens=False)  # noqa: E731
        dec = lambda ids: hf_tok.decode(ids, skip_special_tokens=True)  # noqa: E731
    except ImportError:
        if want_template:
            raise
        from tokenizers import Tokenizer

        p = Path(name_or_path)
        tok = (
            Tokenizer.from_file(str(p / "tokenizer.json"))
            if p.is_dir()
            else Tokenizer.from_pretrained(name_or_path)
        )
        enc = lambda t: tok.encode(t, add_special_tokens=False).ids  # noqa: E731
        dec = lambda ids: tok.decode(ids, skip_special_tokens=True)  # noqa: E731

    class _HFEncoder:
        def encode(self, text: str, disallowed_special: tuple = ()) -> list[int]:  # noqa: ARG002
            return enc(text)

        def decode(self, ids: list[int]) -> str:
            return dec(ids)

    _ENCODER = _HFEncoder()
    _HF_TOKENIZER = None
    _CHAT_TEMPLATE_PATH = ""
    if want_template:
        override = (chat_template or "").strip()
        if override:
            hf_tok.chat_template = Path(override).read_text(encoding="utf-8")
        if getattr(hf_tok, "chat_template", None):
            _HF_TOKENIZER = hf_tok
            _CHAT_TEMPLATE_PATH = override or name_or_path
            _warn_if_preserve_unsupported()
        else:
            logger.warning(
                "exact budget counting requested, but %s has no chat template; "
                "counting raw text with ratio calibration instead.",
                name_or_path,
            )
    prefix = "hf_chat" if _HF_TOKENIZER is not None else "hf"
    _ENCODER_NAME = f"{prefix}:{name_or_path}"
    return _ENCODER_NAME


def set_chat_template_kwargs(kwargs: dict[str, Any] | None) -> None:
    global _CHAT_TEMPLATE_KWARGS
    _CHAT_TEMPLATE_KWARGS = dict(kwargs or {})
    _warn_if_preserve_unsupported()


def _warn_if_preserve_unsupported() -> None:
    tpl = getattr(_HF_TOKENIZER, "chat_template", None) or ""
    if _CHAT_TEMPLATE_KWARGS.get("preserve_thinking") and tpl and "preserve_thinking" not in tpl:
        logger.warning(
            "preserve_thinking=True requested, but the loaded chat template does not "
            "support `preserve_thinking`; pass --budget-chat-template matching the server's "
            "--chat-template so local counts match the server."
        )


def is_exact_prompt_counter() -> bool:
    """True when count_tokens renders full prompts via ``AutoTokenizer.apply_chat_template``."""
    return _ENCODER is not None and _HF_TOKENIZER is not None


def exact_counting_metadata() -> dict[str, Any]:
    if not is_exact_prompt_counter():
        return {}
    return {"exact_budget_counting": True, "budget_chat_template": _CHAT_TEMPLATE_PATH}


def get_encoder():
    """Return a cached tiktoken encoder, or ``None`` if tiktoken is unavailable.

    Defaults to OpenAI's ``o200k_base`` (GPT-4o/4.1 family); override with the
    ``TIKTOKEN_ENCODING`` env var, and fall back to ``cl100k_base``.
    """
    global _ENCODER, _ENCODER_NAME
    if _ENCODER is not None or _ENCODER_NAME == "_failed":
        return _ENCODER
    try:
        import tiktoken

        for name in (os.environ.get("TIKTOKEN_ENCODING") or "o200k_base", "cl100k_base"):
            try:
                _ENCODER = tiktoken.get_encoding(name)
                _ENCODER_NAME = name
                return _ENCODER
            except Exception:  # e.g. vocab download blocked offline
                continue
        _ENCODER_NAME = "_failed"
    except Exception:  # tiktoken not installed
        _ENCODER_NAME = "_failed"
    return _ENCODER


def _iter_text(messages: list[Any] | None):
    """Yield every text piece that contributes to the prompt sent to the model.

    Crucially this includes ``tool_calls[*].function.arguments`` (where a bash
    command lives): a bash-heavy agent stores most of its bytes there, so
    counting only ``content`` would undercount the real prompt by ~2x.
    """
    for msg in messages or []:
        if isinstance(msg, dict):
            reasoning = msg.get("reasoning_content")
            if isinstance(reasoning, str):
                yield reasoning
            content = msg.get("content")
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function") if isinstance(tc, dict) else None
                if isinstance(fn, dict):
                    if fn.get("name"):
                        yield str(fn["name"])
                    if fn.get("arguments"):
                        yield str(fn["arguments"])
        else:
            content = msg
        if isinstance(content, str):
            yield content
        elif isinstance(content, list):
            for item in content:
                if isinstance(item, dict):
                    yield str(item.get("text") or item.get("content") or "")
                else:
                    yield str(item)


def approx_tokens(messages: list[Any] | None) -> int:
    """~4 chars/token estimate (fallback only, when tiktoken is unavailable)."""
    return (sum(len(t) for t in _iter_text(messages)) + 1) // 4


def count_tokens(messages: list[Any] | None) -> tuple[int, str]:
    """Count tokens over ``messages``. Returns ``(tokens, method)``.

    When :func:`set_hf_tokenizer` is configured with ``render_chat_template=True``
    (or an explicit ``chat_template``), full conversations are rendered with the
    model's Jinja chat template + ``BASH_TOOL`` before encoding so counts match
    served ``prompt_tokens`` directly. Otherwise sums message text with the
    active encoder.
    """
    enc = get_encoder()
    if enc is None:
        return approx_tokens(messages), "approx_chars4"
    if (
        _HF_TOKENIZER is not None
        and isinstance(messages, list)
        and any(isinstance(m, dict) and m.get("role") == "user" for m in messages)
    ):
        from .tool_schemas import BASH_TOOL

        rendered = _HF_TOKENIZER.apply_chat_template(
            _normalize_tool_args(messages),
            tools=[BASH_TOOL],
            add_generation_prompt=True,
            tokenize=False,
            **_CHAT_TEMPLATE_KWARGS,
        )
        return len(enc.encode(rendered, disallowed_special=())), str(_ENCODER_NAME)
    total = 0
    for text in _iter_text(messages):
        if text:
            total += len(enc.encode(text, disallowed_special=()))
    return total, f"tiktoken:{_ENCODER_NAME}"


def head_tail_truncate(text: str, keep_tokens: int, budget: int) -> str:
    """Keep the head and tail of ``text`` totalling ~``keep_tokens``, eliding the
    middle with a marker. Cache-friendly: only ever applied to the NEWEST message
    so earlier (cached) messages are never disturbed."""
    enc = get_encoder()
    if enc is None:
        approx_chars = max(keep_tokens * 4, 256)
        if len(text) <= approx_chars:
            return text
        half = approx_chars // 2
        elided = len(text) - 2 * half
        return (
            f"{text[:half]}\n\n[... ~{elided} chars elided to respect the "
            f"{budget}-token context cap; narrow the command, or compact stale "
            f"context with your context-editing tools ...]\n\n{text[-half:]}"
        )
    toks = enc.encode(text, disallowed_special=())
    if len(toks) <= keep_tokens:
        return text
    keep = max(keep_tokens - 48, 128)  # ~48 tokens for the marker; floor 128
    head_n = keep // 2
    tail_n = keep - head_n
    elided = len(toks) - head_n - tail_n
    head = enc.decode(toks[:head_n])
    tail = enc.decode(toks[-tail_n:])
    return (
        f"{head}\n\n[... {elided} tokens elided to respect the {budget}-token "
        f"context cap; narrow the command, or compact stale context with your "
        f"context-editing tools ...]\n\n{tail}"
    )


def annotate(logs_dir: Path | str, step: int, extra: dict[str, Any]) -> None:
    """Merge extra fields into an EXISTING per-turn snapshot without rewriting its
    ``messages`` (best-effort; never raises). Used to add e.g. ``sent_tokens`` (the
    post-compaction context actually sent to the model) after ``record`` captured the
    full pre-compaction context for the transcript."""
    try:
        f = Path(logs_dir) / _SNAPSHOT_DIRNAME / f"turn-{step:04d}.json"
        if not f.exists():
            return
        d = json.loads(f.read_text(encoding="utf-8"))
        d.update(extra)
        f.write_text(json.dumps(d, indent=2, default=str) + "\n", encoding="utf-8")
    except Exception as exc:  # logging side-effect must not crash a run
        logger.debug("annotate snapshot failed at step %s: %s", step, exc)


def record(
    logs_dir: Path | str,
    step: int,
    messages: list[Any],
    *,
    extra: dict[str, Any] | None = None,
) -> None:
    """Persist one per-turn snapshot of the FULL retained context (best-effort;
    never raises so logging can't crash a run)."""
    try:
        d = Path(logs_dir) / _SNAPSHOT_DIRNAME
        d.mkdir(parents=True, exist_ok=True)
        tokens, method = count_tokens(messages)
        payload: dict[str, Any] = {
            "step": step,
            "tokens": tokens,
            "token_method": method,
            "n_messages": len(messages or []),
        }
        if extra:
            payload.update(extra)
        payload["messages"] = messages
        (d / f"turn-{step:04d}.json").write_text(
            json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8"
        )
    except Exception as exc:  # logging side-effect must not crash a run
        logger.debug("context snapshot failed at step %s: %s", step, exc)
