# deep_research_tools

Search tools for deep-research tasks, the retrieval service behind them, and the scripts that
reproduce the BrowseComp-Plus results.

| path | contents |
|---|---|
| [`search_server.py`](search_server.py) | the shared retrieval service: Qwen3-Embedding-8B query encoder, exact inner-product FAISS index over the corpus, `POST /search` and `POST /doc` |
| [`acm/`](acm/) | the zero-shot search tools: the `bcp_search` and `bcp_get_document` commands (`bin/`) and `bcp_retrieval.py`, which turns search results into what the agent sees |
| [`openresearcher/`](openresearcher/) | the search tools used for RL training (description only; the code is not part of this release) |
| [`browsecomp_plus/`](browsecomp_plus/) | BrowseComp-Plus: data preparation, task brief, runner, launch script and grader |

## Search tools

We use two sets of search tools, both backed by the same retrieval service (Qwen3-Embedding-8B,
exact inner-product search over the corpus):

| used for | tools | origin | how the agent sees them |
|---|---|---|---|
| zero-shot evaluation (main results, Figure 17) | `bcp_search`, `bcp_get_document` ([`acm/`](acm/)) | adapted from the BrowseComp-Plus tools of [ACM](https://github.com/lixiaochuan2020/agentic-context-management) | shell commands described in the task brief; top 10 results, 512/128-token previews, 8,192-token documents |
| RL training and the RL evaluation (Table 2) | `web_search`, `web_open`, `web_find` ([`openresearcher/`](openresearcher/)) | the OpenResearcher-style search tools used with the OpenResearcher training data | a skill (`SKILL.md`) mounted into the sandbox; 80-turn limit |

The two sets differ in interface, so numbers from the two setups are not directly comparable.

## Reproducing BrowseComp-Plus

[`browsecomp_plus/run_bcp.sh`](browsecomp_plus/run_bcp.sh) starts `search_server.py` on
127.0.0.1, puts the `acm/` commands on the agent's `PATH` and runs `ClmAgent` on the 830
BrowseComp-Plus questions with the settings of [`configs/bcp.yaml`](../configs/bcp.yaml);
[`browsecomp_plus/grade_bcp.py`](browsecomp_plus/grade_bcp.py) grades the answers with an LLM
judge. The [BrowseComp-Plus README](browsecomp_plus/README.md) gives the setup, the commands,
the settings and the expected results.

The scripts run from a checkout of this repository; this directory is not an installed Python
package.
