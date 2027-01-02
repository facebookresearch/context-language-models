#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Run ClmAgent (clm_harness) on BrowseComp-Plus.

Requirements: this repository installed (``pip install -e ".[hf]"``) and
``requests``. ``run_bcp.sh`` starts the search service and the runner
processes; this script runs one shard of the questions.

Inputs:
  --endpoint      OpenAI-compatible base URL of the served model (".../v1")
  --model         model id as served, with the litellm provider prefix
                  (e.g. "openai/<served-id>")
  --search-url    BrowseComp-Plus search service (../search_server.py; contract in
                  ../acm/bcp_retrieval.py)
  --questions     JSON list of {"id", "question", "answer"} (830 questions,
                  written by prepare_data.py)
  --out           output directory

Agent settings (PAPER_AGENT_KWARGS below): 100 task steps, 4096 new tokens,
temperature 0.7, top_p 0.95, prompt budget 28,672 tokens with a 2,048 reserve,
nudges at 25/50/75%, persistent nudge at 90% of the enforced limit, 6
rollback-retries with a 2,048-token margin, shrink-only edit gate, 60,000-char
observation cap, LM-call cap 224, finalize notice 3 turns before the end
counted on whichever of task steps or LM calls runs out first.

Per question the runner writes
  <out>/results/strict/run_<id>.json   (status as the run ended)
  <out>/results/lenient/run_<id>.json  (status "complete" whenever an answer exists)
  <out>/traj/<id>/                     (ClmAgent logs: trajectory.json, usage.json, ...)
Grade with grade_bcp.py.

Example:
  python run_bcp_clm.py --endpoint http://127.0.0.1:30000/v1 --model openai/qwen36-27b \\
      --search-url http://127.0.0.1:8809 --questions bcp_data/questions.json --out runs/bcp_clm \\
      --budget-tokenizer Qwen/Qwen3.6-27B --shard 0 --num-shards 8
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent / "acm"  # bcp_retrieval.py and the bcp_search / bcp_get_document commands
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(TOOLS))

from bcp_brief import SUBMIT_MARKER, build_brief, extract_final_answer, finalize_message  # noqa: E402

logger = logging.getLogger("bcp_clm")

MAX_STEPS = 100
PAPER_AGENT_KWARGS = dict(
    max_steps=MAX_STEPS,
    max_tokens=4096,
    temperature=0.7,
    top_p=0.95,
    command_timeout=120,
    persistent_bash=True,
    observation_max_chars=60_000,
    context_budget_tokens=28_672,        # prompt tokens
    context_budget_reserve_tokens=2_048,
    nudge_ratios="0.25,0.5,0.75",
    persistent_nudge_ratio=0.9,
    max_num_retry_on_limit=6,
    retry_edit_margin_tokens=2_048,
    finalize_nudge_turns=3,
    lm_call_cap=2 * MAX_STEPS + 24,      # 224
    finalize_on_lm_call_cap=True,
    allow_edit_growth="shrink",
    ctx_hint="default",
    task_template="open_problems",
    enable_thinking=True,
    send_chat_template_kwargs=True,
    emit_ctx_trajectory=False,
)


def relocate_mirror(root: str) -> None:
    """Move the context mirror and the persistent-shell state under ``root``.

    ClmAgent reads these paths from module globals at use time (see
    clm_harness/context_env/paths.py), so several runner processes on one
    machine can each use their own directory. The one system-prompt sentence
    and code example that name the mirror path are rewritten to the new path;
    no other prompt text changes. Must be called before constructing agents.
    """
    from clm_harness.clm_agent import harness as H

    old = H._CTX_DIR
    H._CTX_DIR = f"{root}/.live_ctx"
    H._CTX_FILE = f"{H._CTX_DIR}/LIVE_CTX_MAIN.txt"
    H._STATE_DIR = f"{root}/.bash_ctx_state"
    H._SYSTEM_TEMPLATE = H._SYSTEM_TEMPLATE.replace(old, H._CTX_DIR)


def use_budget_tokenizer(
    name_or_path: str,
    *,
    render_chat_template: bool = False,
    chat_template: str = "",
) -> str:
    """Count budget tokens with the served model's tokenizer instead of tiktoken.

    By default this replaces only the token encoder and keeps ``CLM_TOK_RATIO``
    calibration (matching the released setup). Pass ``render_chat_template=True``
    (or an explicit ``chat_template`` path) to render the full prompt through
    the model's Jinja chat template + tool schema for exact counting.
    """
    from clm_harness.utils import tokens as tk

    return tk.set_hf_tokenizer(
        name_or_path,
        render_chat_template=render_chat_template,
        chat_template=chat_template or None,
    )


def make_agent(*, logs_dir: Path, model: str, endpoint: str, answer_path: str, **overrides):
    from clm_harness.clm_agent.harness import ClmAgent

    kw = dict(PAPER_AGENT_KWARGS)
    kw.update(overrides)
    return ClmAgent(logs_dir=logs_dir, model_name=model, api_base=endpoint,
                    finalize_message=finalize_message(answer_path), **kw)


def episode_paths(work_root: Path, qid: str) -> tuple[Path, Path, str]:
    ep_root = work_root / f"q{qid}"
    work = ep_root / "work"
    return ep_root, work, str(work / "answer.txt")


def bash_env(ep_root: Path, work: Path, tool_url: str) -> dict[str, str]:
    return {
        "BCP_TOOL_URL": tool_url,
        "PATH": f"{TOOLS / 'bin'}:{Path(sys.executable).parent}:" + os.environ.get("PATH", ""),
        "HOME": str(ep_root),
        "TMPDIR": str(work),
        "PYTHONPATH": "",
    }


def _read_json(p: Path):
    try:
        return json.loads(p.read_text())
    except Exception:  # noqa: BLE001
        return None


async def run_question(q: dict, *, args, service, work_root: Path) -> dict:
    from harbor.models.agent.context import AgentContext

    from clm_harness.utils import tokens as tk
    from local_env import LocalBashEnvironment

    qid = str(q["id"])
    t0 = time.time()
    service.reset()
    ep_root, work, answer_path = episode_paths(work_root, qid)
    logs_dir = Path(args.out) / "traj" / qid
    for d in (ep_root, logs_dir):  # files and context snapshots of an unfinished attempt
        shutil.rmtree(d, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    env = LocalBashEnvironment(work, env=bash_env(ep_root, work, service.url),
                               default_timeout=PAPER_AGENT_KWARGS["command_timeout"])
    preserve_thinking = bool(getattr(args, "preserve_thinking", False))
    overrides = {"preserve_thinking": True} if preserve_thinking else {}
    agent = make_agent(logs_dir=logs_dir, model=args.model, endpoint=args.endpoint,
                       answer_path=answer_path, **overrides)
    ctx = AgentContext()
    error = None
    try:
        await agent.setup(env)
        await agent.run(build_brief(answer_path, q["question"]), env, ctx)
    except Exception as e:  # noqa: BLE001 - a crashed episode is recorded as an error
        error = f"{type(e).__name__}: {e}"
        logger.exception("q%s crashed", qid)

    response, answer_source = "", "file"
    try:
        response = Path(answer_path).read_text(encoding="utf-8", errors="replace").strip()
    except Exception:  # noqa: BLE001
        pass
    usage = _read_json(logs_dir / "usage.json") or {}
    traj = _read_json(logs_dir / "trajectory.json") or []
    if not response:
        # Fall back to the first assistant message that states an answer.
        for m in traj:
            c = m.get("content")
            if m.get("role") == "assistant" and isinstance(c, str) and \
                    re.search(r"Exact Answer\s*:", c, re.IGNORECASE):
                response, answer_source = c.strip(), "transcript"
                break

    ended_on_submit = any(SUBMIT_MARKER in json.dumps(m.get("tool_calls") or "")
                          for m in traj[-4:])
    if agent.hit_lm_call_cap or (agent.lm_call_cap and agent.n_lm_calls >= agent.lm_call_cap):
        status = "max_iterations"
    elif error is not None:
        status = "error"
    elif ended_on_submit:
        status = "complete"
    elif usage.get("budget_finalized"):
        status = "context_overflow"
    else:
        status = "incomplete"

    return {
        "query_id": qid,
        "question": q["question"],
        "correct_answer": q.get("answer"),
        "status": status,
        "final_answer": extract_final_answer(response),
        "response": response,
        "result": [{"type": "output_text", "output": response}],
        "answer_source": answer_source,
        "retrieved_docids": sorted(service.retrieved),
        "tool_call_counts": {"search": service.n_search,
                             "get_document": service.n_get_document},
        "usage": {"input_tokens": ctx.n_input_tokens, "output_tokens": ctx.n_output_tokens},
        "num_turns": agent.n_lm_calls,
        "harness_usage": usage,
        "error": error,
        "elapsed_sec": round(time.time() - t0, 1),
        "metadata": {"model": args.model, "agent": "clm_harness.clm_agent.harness:ClmAgent",
                     "agent_kwargs": ({**PAPER_AGENT_KWARGS, **overrides}
                                      if overrides else PAPER_AGENT_KWARGS),
                     "budget_tokenizer": args.budget_tokenizer or "tiktoken",
                     **tk.exact_counting_metadata()},
    }


def write_result(rec: dict, out: Path) -> None:
    for view in ("strict", "lenient"):
        d = out / "results" / view
        d.mkdir(parents=True, exist_ok=True)
        r = dict(rec)
        if view == "lenient" and r["response"]:
            r["status"] = "complete"
        (d / f"run_{rec['query_id']}.json").write_text(
            json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")


def is_finished(out: Path, qid: str) -> bool:
    """Whether a rerun skips the question: its result is on disk and the episode did not
    crash (status "error", e.g. the model server went away)."""
    rec = _read_json(out / "results" / "strict" / f"run_{qid}.json")
    return rec is not None and rec.get("status") != "error"


async def amain(args) -> None:
    from bcp_retrieval import BcpToolService

    out = Path(args.out)
    work_root = Path(args.work_root or (out / "work")).resolve()
    ctx_root = args.ctx_root or str(work_root / f".ctx-{args.shard}-{os.getpid()}")
    relocate_mirror(ctx_root)
    if args.budget_tokenizer:
        logger.info(
            "budget tokenizer: %s",
            use_budget_tokenizer(
                args.budget_tokenizer,
                render_chat_template=bool(
                    args.exact_budget_counting or args.budget_chat_template
                ),
                chat_template=args.budget_chat_template,
            ),
        )

    questions = json.loads(Path(args.questions).read_text())
    if args.qid_file:
        want = Path(args.qid_file).read_text().split()
        by_id = {str(q["id"]): q for q in questions}
        questions = [by_id[i] for i in want if i in by_id]
    questions = [q for i, q in enumerate(questions) if i % args.num_shards == args.shard]
    if args.limit:
        questions = questions[:args.limit]

    service = BcpToolService(args.search_url)
    service.serve()
    for i, q in enumerate(questions, 1):
        qid = str(q["id"])
        if is_finished(out, qid) and not args.force:
            continue
        rec = await run_question(q, args=args, service=service, work_root=work_root)
        write_result(rec, out)
        logger.info("[%d/%d] q%s status=%s calls=%d answer=%r", i, len(questions), qid,
                    rec["status"], rec["num_turns"], rec["final_answer"][:80])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--search-url", required=True)
    ap.add_argument("--questions", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--budget-tokenizer", default="",
                    help="HF id or local dir of the served model's tokenizer; "
                         "empty keeps the package default (tiktoken o200k_base)")
    ap.add_argument("--exact-budget-counting", action="store_true", default=False,
                    help="render full prompts with the model's Jinja chat template + tool schema "
                         "for exact local budget counting (off by default)")
    ap.add_argument("--budget-chat-template", default="",
                    help="optional .jinja chat template override for --exact-budget-counting "
                         "(implies --exact-budget-counting; match server --chat-template)")
    ap.add_argument("--preserve-thinking", action=argparse.BooleanOptionalAction, default=False,
                    help="send chat_template_kwargs.preserve_thinking=True to keep prior <think> "
                         "blocks across user nudges (off by default)")
    ap.add_argument("--work-root", default="", help="per-question working dirs (default <out>/work)")
    ap.add_argument("--ctx-root", default="", help="context mirror dir for this process")
    ap.add_argument("--qid-file", default="")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("LiteLLM").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    asyncio.run(amain(args))


if __name__ == "__main__":
    main()
