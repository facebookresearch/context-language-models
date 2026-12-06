#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Grade run_bcp_clm.py results with an LLM judge (BrowseComp grader prompt).

Strict rule: only episodes with status "complete" and a non-empty response are
sent to the judge; every other episode counts as wrong. Accuracy is reported
over the number of questions in --questions (or --qid-file).

The summary also reports ``judge_failed`` (no reply from the judge after four
attempts) and ``judge_unparsed`` (a reply without a ``correct:`` line). Both are
counted as wrong; if either is above zero, fix the judge endpoint and grade
again before reading the accuracy.

The judge prompt is the BrowseComp grader template from openai/simple-evals,
followed by a short instruction to answer briefly. The judge is any
OpenAI-compatible chat endpoint.

  python grade_bcp.py --results runs/bcp_clm/results/strict --questions bcp_data/questions.json \\
      --judge-endpoint http://127.0.0.1:8001/v1 --judge-model qwen35-27b-judge --out runs/bcp_clm/eval
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

GRADER_TEMPLATE = """\
Judge whether the following [response] to [question] is correct or not based on the precise and unambiguous [correct_answer] below.

[question]: {question}

[response]: {response}

Your judgement must be in the format and criteria specified below:

extracted_final_answer: The final exact answer extracted from the [response]. Put the extracted answer as 'None' if there is no exact, final answer to extract from the response.

[correct_answer]: {correct_answer}

reasoning: Explain why the extracted_final_answer is correct or incorrect based on [correct_answer], focusing only on if there are meaningful differences between [correct_answer] and the extracted_final_answer. Do not comment on any background to the problem, do not attempt to solve the problem, do not argue for any answer different than [correct_answer], focus only on whether the answers match.

correct: Answer 'yes' if extracted_final_answer matches the [correct_answer] given above, or is within a small margin of error for numerical problems. Answer 'no' otherwise, i.e. if there is any inconsistency, ambiguity, non-equivalency, or if the extracted answer is incorrect.

confidence: The extracted confidence score between 0% and 100% from [response]. Put 100 if there is no confidence score available."""

BREVITY = (
    "\n\nIMPORTANT: Do not reason at length. Do not restate the question "
    "or the response. Emit ONLY the four fields above, each on its own "
    "line, and nothing else. Keep `reasoning` to at most one sentence."
)


def judge(endpoint: str, model: str, prompt: str, max_tokens: int) -> str | None:
    key = os.environ.get("JUDGE_API_KEY", "none")
    for attempt in range(4):
        try:
            r = requests.post(f"{endpoint.rstrip('/')}/chat/completions", timeout=600,
                              headers={"Authorization": f"Bearer {key}"},
                              json={"model": model, "max_tokens": max_tokens,
                                    "temperature": 0, "seed": 0,
                                    "messages": [{"role": "user", "content": prompt}]})
            r.raise_for_status()
            return r.json()["choices"][0]["message"].get("content") or ""
        except Exception:  # noqa: BLE001
            time.sleep(2.0 * (attempt + 1))
    return None


def grade_one(rec: dict, gold: dict, a) -> dict:
    qid = str(rec["query_id"])
    out = {"query_id": qid, "status": rec.get("status"), "correct": False,
           "final_answer": rec.get("final_answer", ""), "judge_response": None}
    response = rec.get("response") or ""
    if rec.get("status") != "complete" or not response:
        return out
    prompt = GRADER_TEMPLATE.format(question=gold["question"],
                                    correct_answer=gold["answer"], response=response) + BREVITY
    text = judge(a.judge_endpoint, a.judge_model, prompt, a.max_tokens)
    if text is None:
        out.update(judge_failed=True)
        return out
    verdict = parse_verdict(text)
    out.update(judge_response=text, judge_unparsed=verdict is None, correct=verdict is True)
    return out


VERDICT_RE = re.compile(r"^[\s*_#-]*correct[\s*_]*:[\s*_]*(yes|no)\b", re.IGNORECASE | re.MULTILINE)


def parse_verdict(text: str) -> bool | None:
    """The judge's ``correct:`` field, read from its final answer only.

    A reasoning judge may print its thinking before the answer, and the thinking can
    contain a draft ``correct:`` line. Only the text after the last ``</think>`` is
    read; a reply whose thinking never closes has no verdict. Within the answer, the
    last ``correct:`` line counts. Returns None when there is no verdict."""
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    elif "<think>" in text:
        return None
    found = VERDICT_RE.findall(text)
    return found[-1].lower() == "yes" if found else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--questions", required=True)
    ap.add_argument("--qid-file", default="")
    ap.add_argument("--judge-endpoint", required=True)
    ap.add_argument("--judge-model", required=True)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    gold = {str(q["id"]): q for q in json.loads(Path(a.questions).read_text())}
    qids = Path(a.qid_file).read_text().split() if a.qid_file else list(gold)
    recs = []
    for qid in qids:
        p = Path(a.results) / f"run_{qid}.json"
        if p.exists():
            recs.append(json.loads(p.read_text()))
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        graded = list(ex.map(lambda r: grade_one(r, gold[str(r["query_id"])], a), recs))

    outdir = Path(a.out)
    outdir.mkdir(parents=True, exist_ok=True)
    for g in graded:
        (outdir / f"run_{g['query_id']}_eval.json").write_text(json.dumps(g, indent=1))
    n_correct = sum(g["correct"] for g in graded)
    summary = {"denominator": len(qids), "rollouts": len(recs), "correct": n_correct,
               "accuracy_pct": round(100.0 * n_correct / len(qids), 2) if qids else 0.0,
               "judge_failed": sum(1 for g in graded if g.get("judge_failed")),
               "judge_unparsed": sum(1 for g in graded if g.get("judge_unparsed")),
               "status_counts": {s: sum(1 for g in graded if g["status"] == s)
                                 for s in sorted({g["status"] for g in graded})}}
    (outdir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
