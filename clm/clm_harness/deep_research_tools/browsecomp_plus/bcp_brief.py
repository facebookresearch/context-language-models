# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""BrowseComp-Plus task brief for a bash-only agent, and answer extraction.

The header, search-strategy line and answer format are the BrowseComp-Plus
prompt strings used by the ACM code base (MIT licence,
github.com/lixiaochuan2020/agentic-context-management, ``src/prompts.py``),
copied verbatim. The paragraphs around them describe the two search commands
and the answer file, which are specific to a bash-only agent.

The brief is passed to ``ClmAgent.run`` as the task instruction; with
``task_template=open_problems`` (template ``"{{task}}\\n"``) the user message the
model sees is ``brief.strip() + "\\n"``.
"""
from __future__ import annotations

import re

HEADER = (
    "You are a deep research agent. You need to answer the given question by "
    "interacting with a search engine, using the search tools provided. Please "
    "perform reasoning and use the tools step by step, in an interleaved manner. "
    "You may use the tools multiple times."
)

SEARCH_STRATEGY = (
    "IMPORTANT: Search snippets are often incomplete. Before answering, always "
    "retrieve and examine at least one full document using get_document."
)

# The doubled braces are part of the text the model sees.
ANSWER_FORMAT = (
    "Your response should be in the following format:\n"
    "Explanation: {{your explanation for your final answer. For this explanation "
    "section only, you should cite your evidence documents inline by enclosing "
    "their docids in square brackets [] at the end of sentences. For example, [20].}}\n"
    "Exact Answer: {{your succinct, final answer}}\n"
    "Confidence: {{your confidence score between 0% and 100% for your answer}}"
)

TOOLS_BLOCK = """\
The search engine is exposed as two commands on your PATH (run them with your
`bash` tool, one command per turn):

    bcp_search "<query>"        Search the corpus. Returns the top-10 documents
                                as `[i] docid=<id> score=<s>` followed by a
                                preview of each document.
    bcp_get_document <docid>    Print the full text of one document.

These are ordinary programs: quote your query, and you may pipe or redirect
their output like any other command (e.g. `bcp_search "..." | head -60`, or
`> notes.txt` to keep material out of your context). There is no internet
access; these two commands are the only way to reach the corpus.
"""

ANSWER_FILE_BLOCK = """\
Write that response -- all three lines -- to the file `<ANSWER_PATH>`, which is
just `answer.txt` in your starting directory (a heredoc is the easiest way:
`cat > <ANSWER_PATH> <<'EOF' ... EOF`). Do this EARLY, on your first plausible
candidate, and rewrite it whenever you learn something better. You may
overwrite it as often as you like; the LAST version you write is what is
graded, so write a best-effort answer early and improve it as you learn more.
Only after the file is in place, submit with the standalone command
`echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`."""

SUBMIT_MARKER = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"


def build_brief(answer_path: str, question: str) -> str:
    """The full task instruction for one question."""
    return (
        HEADER + "\n\n"
        + TOOLS_BLOCK + "\n"
        + SEARCH_STRATEGY + "\n\n"
        + ANSWER_FORMAT + "\n\n"
        + ANSWER_FILE_BLOCK.replace("<ANSWER_PATH>", answer_path) + "\n\n"
        + "Question: " + question.strip() + "\n"
    )


def finalize_message(answer_path: str) -> str:
    """Appended to the harness's end-of-run notice (``finalize_message`` kwarg)."""
    return (f"Concretely: write your Explanation / Exact Answer / Confidence block "
            f"to {answer_path} now, with your best current guess even if you are "
            f"unsure -- an empty file is scored wrong.")


def extract_final_answer(response_text: str) -> str:
    """Text after the last 'Exact Answer:' line (markdown bold tolerated)."""
    matches = re.findall(r"Exact Answer:\s*\**\s*(.+?)(?:\n|$)",
                         response_text or "", re.DOTALL)
    return matches[-1].strip().rstrip("*").strip() if matches else ""
