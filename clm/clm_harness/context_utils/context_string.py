# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Context-as-a-string round-trip: render the message log to an editable string
and map an arbitrarily-edited string back to a legal chat-template message list.

Used by ``clm_agent``, which lets the model rewrite its own context as free
text by editing a mirror file on disk via bash. The editable region (turns after
the protected system+task prefix) is rendered with per-turn role headers so roles
survive arbitrary edits (turns numbered 1,2,3,... from the top of the editable
region — the hidden system+task prefix is not counted)::

    [[CTX_TURN 1 role=assistant]]
    <the turn's text, exactly as the model saw it>

    [[CTX_TURN 2 role=tool]]
    <observation ...>

The model edits the turns' TEXT (content it has already seen); the headers ride
along untouched. :func:`parse_back` is deliberately tolerant: it re-pins the
protected prefix from the originals (so the system/task contract can't be
corrupted), recovers turns from whatever headers remain (stray leading/inter-
header text becomes a user note), drops emptied turns, and merges consecutive
same-role turns so the result is faithful to chat-template rules. History is
reconstructed as plain role+text (tool-call structure is not preserved across an
edit) — the price of "edit the raw string however you like", and always legal.
The harness instead uses :func:`reconcile_editable`, which keeps the turns an
edit did not touch exactly as they were.

Dependency-free (stdlib only) so it is unit-testable without the serving stack.
"""

from __future__ import annotations

import re
from copy import deepcopy
from typing import Any

# Distinctive, line-anchored turn header. Unlikely to collide with real content;
# if the model damages one, parse_back still recovers the rest best-effort.
_HEADER_RE = re.compile(r"^\[\[CTX_TURN\s+(\d+)\s+role=([A-Za-z]+)\]\]\s*$", re.M)
_VALID_ROLES = {"system", "user", "assistant", "tool"}


def content_text(content: Any) -> str | None:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and part.get("type") in (None, "text") and isinstance(
                part.get("text"), str
            ):
                parts.append(part["text"])
            else:
                return None
        return "".join(parts)
    return None


def rendered_text(msg: dict[str, Any]) -> str:
    """The text the model saw for a turn: reasoning, then content, then the issued
    command (tool_calls name + args). Bash observations don't echo the command, so
    this makes a turn's command part of its editable text."""
    parts: list[str] = []
    rc = msg.get("reasoning_content")
    if isinstance(rc, str) and rc:
        parts.append(rc)
    ct = content_text(msg.get("content"))
    if ct:
        parts.append(ct)
    for tc in msg.get("tool_calls") or []:
        fn = (tc or {}).get("function") or {}
        args = fn.get("arguments")
        if not isinstance(args, str):
            import json

            try:
                args = json.dumps(args or {})
            except Exception:
                args = ""
        piece = f"{fn.get('name', '')} {args}".strip()
        if piece:
            parts.append(piece)
    return "\n".join(p for p in parts if p)


def render_editable(messages: list[dict[str, Any]], protect: int = 2) -> str:
    """Render the editable region (turns >= ``protect``) as a headered string that
    the model may transform freely."""
    blocks: list[str] = []
    # Number editable turns 1,2,3,... from the top of the editable region (NOT the raw
    # message index): the protected system+task prefix is hidden, so a 1-based count is
    # what the model naturally references. reconcile_editable maps it back to the message.
    for n, i in enumerate(range(protect, len(messages)), start=1):
        m = messages[i]
        blocks.append(f"[[CTX_TURN {n} role={m.get('role', 'user')}]]\n{rendered_text(m)}")
    return "\n\n".join(blocks)


def parse_back(edited: Any, protected: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Map an arbitrarily-edited context string back to a legal message list.

    ``protected`` is the untouchable prefix (system + initial task) re-pinned from
    the originals. Whatever role headers survive define the remaining turns; stray
    text before/between headers becomes a user note; ``assistant`` stays assistant
    and every other role folds to ``user`` (tool structure is not reconstructed).
    The result is normalised (drop empty, merge consecutive same-role)."""
    text = edited if isinstance(edited, str) else str(edited)
    matches = list(_HEADER_RE.finditer(text))

    sections: list[tuple[str, str]] = []
    if not matches:
        body = text.strip()
        if body:
            sections.append(("user", body))
    else:
        lead = text[: matches[0].start()].strip()
        if lead:
            sections.append(("user", lead))
        for k, mt in enumerate(matches):
            role = mt.group(2).lower()
            if role not in _VALID_ROLES:
                role = "user"
            start = mt.end()
            end = matches[k + 1].start() if k + 1 < len(matches) else len(text)
            body = text[start:end].strip()
            if body:
                sections.append((role, body))

    msgs: list[dict[str, Any]] = [dict(m) for m in protected]
    for role, body in sections:
        # No tool-call structure is reconstructed: assistant stays assistant,
        # everything else (user/tool/system-in-body) becomes a plain user turn.
        msgs.append({"role": "assistant" if role == "assistant" else "user", "content": body})
    return _normalize(msgs, protect=len(protected))


def _lf(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def reconcile_editable(
    edited: str, original: list[dict[str, Any]], protect: int = 2,
) -> list[dict[str, Any]]:
    """Map an edited mirror back onto the messages that rendered it. Unchanged turns
    keep all their fields; an edited turn keeps its fields only if it is plain text,
    otherwise it becomes a text turn, as do the other members of a tool exchange the
    edit broke. A duplicated header raises ``ValueError``.

    Turns are compared with their line endings normalized: an edit that opens the mirror
    in text mode, and the read-back itself, turn every CRLF or CR in the file into LF."""
    edited = _lf(edited)
    literal = any(_HEADER_RE.search(_lf(rendered_text(m))) for m in original[protect:])
    matches: list[re.Match[str]] = []
    skip_to = 0
    for match in _HEADER_RE.finditer(edited):
        if match.start() < skip_to:
            continue
        matches.append(match)
        # A turn whose own text has header lines (e.g. a printed mirror) is one block
        # while it is unchanged.
        index = protect + int(match.group(1)) - 1
        if literal and protect <= index < len(original):
            text = _lf(rendered_text(original[index])).strip()
            rest = edited[match.end():].lstrip()
            tail = rest[len(text):].lstrip()
            if rest.startswith(text) and (not tail or _HEADER_RE.match(tail)):
                skip_to = len(edited) - len(tail)

    result = deepcopy(original[:protect])
    sources: list[int | None] = list(range(protect))
    lead = (edited[:matches[0].start()] if matches else edited).strip()
    if lead:
        result.append({"role": "user", "content": lead})
        sources.append(None)
    seen: set[int] = set()
    for k, match in enumerate(matches):
        number, role = int(match.group(1)), match.group(2).lower()
        if number in seen:
            if literal:  # leftover header lines of an edited turn: no way to tell them apart
                return parse_back(edited, original[:protect])
            raise ValueError(f"duplicate CTX_TURN {number}; keep each header only once")
        seen.add(number)
        end = matches[k + 1].start() if k + 1 < len(matches) else len(edited)
        body = edited[match.end():end].strip()
        index = protect + number - 1
        old = original[index] if protect <= index < len(original) else None
        same_role = old is not None and role == old.get("role", "user")
        if same_role and body == _lf(rendered_text(old)).strip():
            message = deepcopy(old)
        elif not body:
            continue
        elif (same_role and role in ("assistant", "user", "tool")
              and isinstance(old.get("content"), str)
              and not old.get("reasoning_content") and not old.get("tool_calls")):
            message = dict(deepcopy(old), content=body)
        else:
            message = {"role": "assistant" if role == "assistant" else "user", "content": body}
        result.append(message)
        sources.append(index if old is not None else None)

    # A call and its results must stay one contiguous exchange, else its kept members
    # become text so no orphan call or result is sent.
    positions = {source: i for i, source in enumerate(sources) if source is not None}
    for start, message in enumerate(original):
        if not message.get("tool_calls"):
            continue
        stop = start + 1
        while stop < len(original) and original[stop].get("role") == "tool":
            stop += 1
        members = [positions[i] for i in range(start, stop) if i in positions]
        first = positions.get(start)
        if not members or (first is not None
                           and members == list(range(first, first + stop - start))
                           and result[first].get("tool_calls") == message["tool_calls"]
                           and all(result[i].get("role") == "tool" for i in members[1:])):
            continue
        if members[0] < protect:
            raise ValueError("edit would break a tool exchange in the protected prefix")
        for i in members:
            result[i] = {"role": "assistant" if result[i].get("role") == "assistant" else "user",
                         "content": rendered_text(result[i])}
    return result


def _normalize(messages: list[dict[str, Any]], protect: int) -> list[dict[str, Any]]:
    """Legal, template-faithful message list: drop emptied turns and merge
    consecutive same-role turns. The protected prefix is preserved verbatim."""
    kept: list[dict[str, Any]] = []
    for i, m in enumerate(messages):
        if i < protect:
            kept.append(m)
            continue
        c = content_text(m.get("content"))
        if c and c.strip():
            kept.append(m)

    merged: list[dict[str, Any]] = []
    for i, m in enumerate(kept):
        if (
            merged
            and i >= protect
            and len(merged) > protect
            and m.get("role") in ("user", "assistant")
            and merged[-1].get("role") == m.get("role")
        ):
            prev = content_text(merged[-1].get("content")) or ""
            cur = content_text(m.get("content")) or ""
            merged[-1] = {"role": m["role"], "content": (prev + "\n\n" + cur).strip()}
        else:
            merged.append(m)
    return merged
