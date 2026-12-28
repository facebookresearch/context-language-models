# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Optional parallel sub-agents for ``ClmAgent`` (``subagents=true``).

Writing an idle slot file ``<ctx_dir>/SUBCTX_<i>.txt`` launches a sub-agent: a file with
``[[CTX_TURN`` headers is a fork of the main context, anything else is a brief. Each
sub-agent is an asyncio task running a bounded ``bash`` loop in the same sandbox. When it
ends, its slot file moves to ``<ctx_dir>/finished_subagents/<sub_id>/`` next to
``final_message.txt``; its record is written to ``<logs_dir>/subagents/<sub_id>/``.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from ..agent_trajectory_format.harness_export import response_metrics
from ..context_utils.context_string import parse_back
from ..utils import pricing
from ..utils import tokens as tk
from ..utils.budget import BudgetController
from ..utils.finish_policy import SUBMIT_MARKER, is_submit_command

logger = logging.getLogger(__name__)

_PROMPTS = yaml.safe_load(Path(__file__).with_name("prompts.yaml").read_text(encoding="utf-8"))
SLOT_PREFIX = "SUBCTX_"
FORK_MARKER = "[[CTX_TURN"
FINAL_MESSAGE_CHARS = 4000
BUDGET_WARNING_FRACTION = 0.75
_FORBIDDEN = (SLOT_PREFIX, "LIVE_CTX_MAIN")
_USAGE_KEYS = (
    "prompt_tokens", "completion_tokens", "total_tokens", "reasoning_tokens",
    "cache_read_input_tokens", "cache_creation_input_tokens", "cached_tokens",
)


@dataclass(frozen=True)
class SubagentConfig:
    n_slots: int = 5
    max_steps: int = 40
    lifetime_cap: int = 24

    @classmethod
    def from_kwargs(cls, n_slots: Any = 5, max_steps: Any = 40, lifetime_cap: Any = 24,
                    self_compact: bool = False) -> "SubagentConfig":
        if self_compact:
            raise NotImplementedError("subagent_self_compact=true is not implemented")
        cfg = cls(int(n_slots), int(max_steps), int(lifetime_cap))
        if cfg.n_slots < 1 or cfg.max_steps < 1 or cfg.lifetime_cap < 0:
            raise ValueError("n_subagent_slots and subagent_max_steps must be >= 1 and "
                             f"subagent_lifetime_cap >= 0, got {cfg}")
        return cfg


def add_user_note(messages: list[dict[str, Any]], text: str) -> None:
    """Append a user turn, merged into the last turn if that is already a user turn."""
    if messages and messages[-1].get("role") == "user":
        last = messages[-1]
        last["content"] = (str(last.get("content") or "").rstrip("\n") + "\n\n" + text).lstrip()
    else:
        messages.append({"role": "user", "content": text})


@dataclass
class _Worker:
    slot: int
    launch: int
    sub_id: str
    mode: str
    messages: list[dict[str, Any]]
    dir: Path
    spawn_call: int
    spawn_time_s: float
    spawn_command: str
    status: str = "running"
    steps: int = 0
    n_lm_calls: int = 0
    usage: dict[str, int] = field(default_factory=lambda: dict.fromkeys(_USAGE_KEYS, 0))
    cost_usd: float = 0.0
    metrics: list[dict[str, Any]] = field(default_factory=list)
    timing: list[dict[str, Any]] = field(default_factory=list)
    final_message: str = ""
    end_time_s: float | None = None
    fold_call: int | None = None
    fold_time_s: float | None = None
    finishing: bool = False
    budget_warning_tokens: int | None = None
    cancel_reason: str | None = None
    recorded: bool = False
    task: asyncio.Task | None = None
    n_snaps: int = 0


class SubagentPool:
    def __init__(self, agent: Any, cfg: SubagentConfig) -> None:
        self.agent = agent
        self.env = agent._ctx
        self.cfg = cfg
        self.ctx_dir = self.env.paths.ctx_dir
        self.finished_dir = f"{self.ctx_dir}/finished_subagents"
        self.state_root = f"{self.env.paths.state_dir}_sub"
        self._environment: Any = None
        self._t0 = time.monotonic()
        self._running: dict[int, _Worker] = {}
        self._last_hash: dict[int, str] = {}
        self._cap_noted: dict[int, str] = {}
        self._launch_no: dict[int, int] = {}
        self._workers: list[_Worker] = []
        self.n_cap_refusals = 0

    def slot_path(self, slot: int) -> str:
        return f"{self.ctx_dir}/{SLOT_PREFIX}{slot}.txt"

    def _now(self) -> float:
        return round(time.monotonic() - self._t0, 3)

    def _prompt(self, key: str, **values: Any) -> str:
        values = {"max_steps": self.cfg.max_steps, "submit": SUBMIT_MARKER, **values}
        text = _PROMPTS[key]
        for k, v in values.items():
            text = text.replace("{{" + k + "}}", str(v))
        return text

    def prompt_addendum(self) -> str:
        cap = self.cfg.lifetime_cap
        return self._prompt(
            "subagent_addendum", n_slots=self.cfg.n_slots, last_slot=self.cfg.n_slots - 1,
            ctx_dir=self.ctx_dir, ctx_file=self.env.paths.ctx_file,
            finished_dir=self.finished_dir,
            lifetime_clause=f", {cap} launches over the whole run" if cap else "",
        ).rstrip("\n")

    def system_prompt(self) -> str:
        return self._prompt("subagent_system").strip("\n")

    def seed_messages(self, content: str) -> tuple[list[dict[str, Any]], str]:
        sys_msg = {"role": "system", "content": self.system_prompt()}
        if FORK_MARKER in content:
            try:
                msgs = parse_back(content, [sys_msg])
            except Exception:
                logger.warning("SUBCTX fork could not be parsed; reading it as a brief")
                msgs = []
            if len(msgs) > 1:
                msgs[0] = dict(sys_msg)
                if msgs[1].get("role") != "user":
                    msgs.insert(1, {"role": "user",
                                    "content": self._prompt("subagent_fork_header").strip("\n")})
                add_user_note(msgs, self._prompt("subagent_fork_note").strip("\n"))
                return msgs, "fork"
        return [sys_msg, {"role": "user", "content": content.strip()}], "brief"

    async def setup(self, environment: Any) -> None:
        self._environment = environment
        self._t0 = time.monotonic()
        await environment.exec(command=f"mkdir -p {self.finished_dir} {self.state_root}",
                               timeout_sec=10)

    async def poll(self, command: str) -> tuple[str, bool]:
        """After each main-agent command: report ended sub-agents, stop those whose slot
        file was deleted, launch new or edited idle slots. Returns ``(note, launched)``."""
        notes: list[str] = []
        for slot, w in list(self._running.items()):
            if w.task.done():
                self._fold(w)
                notes.append(f"{SLOT_PREFIX}{slot} finished ({w.status}, {w.steps} steps) "
                             f"-> {self.finished_dir}/{w.sub_id}/")
        present = await self._present_slots()
        spawned = False
        if present is not None:
            for slot, w in list(self._running.items()):
                if slot not in present and not w.finishing:
                    await self._stop(w, "cancelled_by_parent")
                    self._fold(w)
                    notes.append(f"{SLOT_PREFIX}{slot} stopped (slot file deleted, {w.steps} "
                                 f"steps) -> {self.finished_dir}/{w.sub_id}/")
            for slot in sorted(present - set(self._running)):
                note, launched = await self._maybe_launch(slot, command)
                notes += [note] if note else []
                spawned = spawned or launched
        if self._workers:
            running = sum(1 for w in self._running.values() if not w.task.done())
            cap = f" (cap {self.cfg.lifetime_cap})" if self.cfg.lifetime_cap else ""
            notes.append(f"sub-agents: {running}/{self.cfg.n_slots} running, "
                         f"{len(self._workers)} launched{cap}")
        return ("\n[" + "; ".join(notes) + "]") if notes else "", spawned

    async def _present_slots(self) -> set[int] | None:
        try:
            res = await self._environment.exec(command=f"ls -1 {self.ctx_dir} 2>/dev/null",
                                               timeout_sec=10)
        except Exception as exc:
            logger.warning("sub-agent slot scan failed: %s", exc)
            return None
        if res.return_code != 0:
            logger.warning("sub-agent slot scan failed: exit code %s", res.return_code)
            return None
        names = (res.stdout or "").split()
        return {i for i in range(self.cfg.n_slots) if f"{SLOT_PREFIX}{i}.txt" in names}

    async def _read_slot(self, slot: int) -> str | None:
        fd, tmp = tempfile.mkstemp(prefix=f"subctx_{slot}_", suffix=".txt")
        os.close(fd)
        try:
            await self._environment.download_file(self.slot_path(slot), tmp)
            return Path(tmp).read_text(encoding="utf-8", errors="replace")
        except Exception:
            return None
        finally:
            Path(tmp).unlink(missing_ok=True)

    async def _maybe_launch(self, slot: int, command: str) -> tuple[str, bool]:
        content = await self._read_slot(slot)
        if not content or not content.strip():
            return "", False
        digest = hashlib.sha1(content.encode("utf-8", "replace")).hexdigest()
        if self._last_hash.get(slot) == digest:
            return "", False
        cap = self.cfg.lifetime_cap
        if cap and len(self._workers) >= cap:
            if self._cap_noted.get(slot) == digest:
                return "", False
            self._cap_noted[slot] = digest
            self.n_cap_refusals += 1
            return f"{SLOT_PREFIX}{slot} not launched: lifetime cap of {cap} sub-agents reached", False
        self._last_hash[slot] = digest
        n = self._launch_no[slot] = self._launch_no.get(slot, 0) + 1
        sub_id = f"subctx_{slot}_{n}"
        messages, mode = self.seed_messages(content)
        w = _Worker(slot=slot, launch=n, sub_id=sub_id, mode=mode, messages=messages,
                    dir=Path(self.agent.logs_dir) / "subagents" / sub_id,
                    spawn_call=self.agent.n_lm_calls, spawn_time_s=self._now(),
                    spawn_command=(command or "")[:200])
        w.dir.mkdir(parents=True, exist_ok=True)
        (w.dir / "brief.txt").write_text(content, encoding="utf-8")
        self._write_link(w)
        self._workers.append(w)
        self._running[slot] = w
        w.task = asyncio.create_task(self._run(w), name=sub_id)
        return f"{SLOT_PREFIX}{slot} launched as {sub_id} ({mode})", True

    def _fold(self, w: _Worker) -> None:
        self._running.pop(w.slot, None)
        self._last_hash.pop(w.slot, None)
        w.fold_call = self.agent.n_lm_calls
        w.fold_time_s = self._now()
        self._write_link(w)

    async def _stop(self, w: _Worker, reason: str) -> None:
        if w.task.done():
            return
        w.cancel_reason = reason
        w.task.cancel()
        try:
            await w.task
        except asyncio.CancelledError:
            pass
        if not w.recorded:
            w.status = reason
            w.end_time_s = self._now()
            self._write_record(w)

    async def cancel_all(self) -> None:
        for w in list(self._running.values()):
            await self._stop(w, "cancelled_end_of_run")
        self._running.clear()

    async def _run(self, w: _Worker) -> None:
        try:
            await self._loop(w)
        except asyncio.CancelledError:
            w.status = w.cancel_reason or "cancelled"
            w.metrics += [{}] * max(w.n_lm_calls - len(w.metrics), 0)
        except Exception as exc:
            logger.warning("sub-agent %s failed: %s: %s", w.sub_id, type(exc).__name__, exc)
            w.status = f"error:{type(exc).__name__}"
        w.end_time_s = self._now()
        w.final_message = self._last_assistant_text(w.messages)
        self._write_record(w)
        if w.status != "cancelled_end_of_run":
            try:
                await self._finalize_sandbox(w)
            except asyncio.CancelledError:
                pass
            except Exception as exc:
                logger.warning("sub-agent %s: sandbox finalisation failed: %s", w.sub_id, exc)

    async def _loop(self, w: _Worker) -> None:
        from .harness import ClmAgent, _extract_tool_call, _is_context_overflow

        agent, env, environment = self.agent, self.env, self._environment
        model = agent.model_name or "anthropic/claude-haiku-4-5"
        state_dir = f"{self.state_root}/{w.sub_id}"
        if env.persistent_bash:
            main = env.paths.state_dir
            await environment.exec(command=(f"mkdir -p {state_dir} && (cp {main}/cwd {main}/env "
                                            f"{state_dir}/ 2>/dev/null || true)"), timeout_sec=10)
        budget = BudgetController(agent.context_budget_tokens or 0,
                                  reserve_tokens=agent.context_budget_reserve_tokens,
                                  nudge_ratios=[], max_num_retry_on_limit=0, protect_prefix=1)
        messages = w.messages
        warned = False
        w.status = "max_steps"
        while w.steps < self.cfg.max_steps:
            if w.n_lm_calls >= 2 * self.cfg.max_steps:
                w.status = "max_calls"
                break
            dec = budget.evaluate(messages)
            messages.extend(dec.messages)
            if dec.log:
                w.timing.append({"step": w.steps + 1, **dec.log})
            if dec.action == "stop":
                w.status = "budget"
                break
            if dec.action == "continue" and not warned and budget.enabled:
                tokens = budget.count(messages)
                limit = budget.strict_target
                if tokens >= BUDGET_WARNING_FRACTION * limit:
                    warned = True
                    w.budget_warning_tokens = tokens
                    add_user_note(messages, self._prompt(
                        "subagent_budget_warning", tokens=tokens, limit=limit,
                        pct=round(100 * tokens / limit)).strip("\n"))
                    w.timing.append({"step": w.steps + 1, "budget_warning": True,
                                     "tokens": tokens})
            tk.record(w.dir, w.n_snaps, messages, extra={"kind": "agent"})
            w.n_snaps += 1
            w.n_lm_calls += 1
            t0 = time.monotonic()
            try:
                # The base query path: subclass hooks (e.g. ClmStream) are for the main agent.
                response = await ClmAgent._query_with_retry(agent, model, messages)
            except Exception as exc:
                w.metrics.append({})
                w.status = "budget" if _is_context_overflow(exc) else f"error:{type(exc).__name__}"
                break
            llm_s = round(time.monotonic() - t0, 1)
            budget.calibrate(response, messages)
            ClmAgent._accumulate_usage(response, w.usage)
            w.cost_usd += pricing.completion_cost_usd(response, model)
            w.metrics.append(response_metrics(response))

            msg = response.choices[0].message.model_dump()
            msg["content"] = msg.get("content") or ""
            action = _extract_tool_call(msg)
            call_id = action.get("tool_call_id") or ""
            if action["type"] == "context_status":
                messages += [msg, {"role": "tool", "tool_call_id": call_id,
                                   "content": "(context_status is not available; use `bash`.)"}]
            elif action["type"] not in ("command", "done"):
                msg.pop("tool_calls", None)
                messages += [msg, {"role": "user", "content": (
                    "(No tool call in your last turn. Issue your next `bash` command; "
                    f"finish with `echo {SUBMIT_MARKER}`.)")}]
            if action["type"] not in ("command", "done"):
                w.timing.append({"step": w.steps + 1, "llm_s": llm_s, "empty_turn": True})
                continue

            w.steps += 1
            command = action.get("command") or ""
            t1 = time.monotonic()
            refused = next((s for s in _FORBIDDEN if s in command), None)
            if refused:
                rc = 1
                content = f"[not run: sub-agents cannot touch {refused}* files]\n\n(exit_code=1)"
            else:
                result = await environment.exec(command=env.wrap(command, state_dir=state_dir),
                                                timeout_sec=env.command_timeout)
                rc = result.return_code
                content = env.append_submit_warning(command, env.format_tool_result(result))
                if budget.enabled:
                    content = budget.cap_newest_output(messages + [msg], content)
            messages += [msg, {"role": "tool", "tool_call_id": call_id, "content": content}]
            w.timing.append({"step": w.steps, "llm_s": llm_s,
                             "bash_s": round(time.monotonic() - t1, 1),
                             "return_code": rc, "cmd": command[:200],
                             **({"refused": True} if refused else {})})
            if not refused and is_submit_command(command) and rc == 0 and SUBMIT_MARKER in content:
                w.status = "completed"
                break

    @staticmethod
    def _last_assistant_text(messages: list[dict[str, Any]]) -> str:
        """The last assistant text, or its reasoning when the content is empty."""
        for m in reversed(messages):
            if m.get("role") != "assistant":
                continue
            text = str(m.get("content") or "").strip()
            if text:
                if len(text) > FINAL_MESSAGE_CHARS:
                    text = text[:FINAL_MESSAGE_CHARS] + "\n[... truncated]"
                return text
            reasoning = str(m.get("reasoning_content") or "").strip()
            if reasoning:
                if len(reasoning) > FINAL_MESSAGE_CHARS:
                    reasoning = "[... truncated]\n" + reasoning[-FINAL_MESSAGE_CHARS:]
                return reasoning
        return ""

    def summary(self, w: _Worker) -> dict[str, Any]:
        return {
            "sub_id": w.sub_id, "slot": w.slot, "launch": w.launch, "mode": w.mode,
            "status": w.status, "steps": w.steps, "n_lm_calls": w.n_lm_calls,
            "max_steps": self.cfg.max_steps, "spawn_time_s": w.spawn_time_s,
            "end_time_s": w.end_time_s, "budget_warning_tokens": w.budget_warning_tokens,
            "cost_usd": w.cost_usd, **w.usage,
            "finished_dir": f"{self.finished_dir}/{w.sub_id}",
        }

    def _link(self, w: _Worker) -> dict[str, Any]:
        fold = None
        if w.fold_call is not None:
            fold = {"main_lm_call": w.fold_call, "time_s": w.fold_time_s,
                    "path": f"{self.finished_dir}/{w.sub_id}"}
        return {"sub_id": w.sub_id, "slot": w.slot, "launch": w.launch, "mode": w.mode,
                "status": w.status,
                "spawn": {"main_lm_call": w.spawn_call, "time_s": w.spawn_time_s,
                          "path": self.slot_path(w.slot), "command": w.spawn_command},
                "fold": fold}

    def _write_link(self, w: _Worker) -> None:
        w.dir.mkdir(parents=True, exist_ok=True)
        (w.dir / "link.json").write_text(json.dumps(self._link(w), indent=2) + "\n")

    def _write_record(self, w: _Worker) -> None:
        tk.record(w.dir, w.n_snaps, w.messages, extra={"kind": "final"})
        w.n_snaps += 1
        (w.dir / "trajectory.json").write_text(json.dumps(w.messages, indent=2, default=str) + "\n")
        (w.dir / "timing.json").write_text(json.dumps(w.timing, indent=2) + "\n")
        (w.dir / "summary.json").write_text(json.dumps(self.summary(w), indent=2) + "\n")
        (w.dir / "final_message.txt").write_text(w.final_message, encoding="utf-8")
        self._write_link(w)
        w.recorded = True

    async def _finalize_sandbox(self, w: _Worker) -> None:
        w.finishing = True
        fin = f"{self.finished_dir}/{w.sub_id}"
        res = await self._environment.exec(
            command=(f"mkdir -p {fin} && (mv {self.slot_path(w.slot)} {fin}/brief.txt "
                     f"2>/dev/null || true) && test -f {fin}/brief.txt"), timeout_sec=10)
        if res.return_code != 0:
            await self._environment.upload_file(str(w.dir / "brief.txt"), f"{fin}/brief.txt")
        await self._environment.upload_file(str(w.dir / "final_message.txt"),
                                            f"{fin}/final_message.txt")

    def records(self) -> list[dict[str, Any]]:
        return [{**self.summary(w), "dir": str(w.dir), "metrics": list(w.metrics),
                 "spawn_call": w.spawn_call, "fold_call": w.fold_call, "link": self._link(w)}
                for w in self._workers]

    def usage_report(self, main_usage: dict[str, int], main_cost: float, n_lm_calls: int,
                     n_bash: int) -> dict[str, Any]:
        """``usage.json`` keys: run totals at the top level, plus the ``main`` and
        ``subagents`` parts."""
        ws = self._workers
        sub: dict[str, Any] = {k: sum(w.usage[k] for w in ws) for k in _USAGE_KEYS}
        by_status: dict[str, int] = {}
        for w in ws:
            by_status[w.status] = by_status.get(w.status, 0) + 1
        sub.update(cost_usd=sum(w.cost_usd for w in ws),
                   n_lm_calls=sum(w.n_lm_calls for w in ws), n_bash=sum(w.steps for w in ws),
                   n_launched=len(ws), n_lifetime_cap_refusals=self.n_cap_refusals,
                   by_status=by_status, n_slots=self.cfg.n_slots,
                   max_steps=self.cfg.max_steps, lifetime_cap=self.cfg.lifetime_cap)
        return {**{k: v + sub[k] for k, v in main_usage.items()},
                "cost_usd": main_cost + sub["cost_usd"], "usage_scope": "main+subagents",
                "main": {**main_usage, "cost_usd": main_cost, "n_lm_calls": n_lm_calls,
                         "n_bash": n_bash},
                "subagents": sub}

    def add_to_context(self, context: Any) -> None:
        context.cost_usd += sum(w.cost_usd for w in self._workers)
        context.n_input_tokens += sum(w.usage["prompt_tokens"] for w in self._workers)
        context.n_output_tokens += sum(w.usage["completion_tokens"] for w in self._workers)
