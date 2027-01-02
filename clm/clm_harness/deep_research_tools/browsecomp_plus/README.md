# BrowseComp-Plus

CLM on [BrowseComp-Plus](https://github.com/texttron/BrowseComp-Plus) (BCP): 830 deep-research
questions answered from a fixed corpus of 100,195 web documents. The runner gives the unmodified
`ClmAgent` from [`clm_harness`](../../) one `bash` tool; the corpus is reached through
two shell commands, `bcp_search` and `bcp_get_document`, the zero-shot search tools in
[`../acm/`](../acm/) (see [`deep_research_tools`](../README.md)). No container runtime is needed:
each question runs in its own working directory on the local machine.

| file | role |
|---|---|
| `prepare_data.py` | downloads the questions (and decrypts them), the corpus and the prebuilt Qwen3-Embedding-8B index from Hugging Face |
| `../search_server.py` | the retrieval service: Qwen3-Embedding-8B query encoder, exact inner-product FAISS index, `POST /search` and `POST /doc` |
| `run_bcp.sh` | launch script: checks the model server, starts the search service, runs the runner processes |
| `run_bcp_clm.py` | runner: one `ClmAgent` episode per question; the agent settings are `PAPER_AGENT_KWARGS` at its top |
| `bcp_brief.py` | the task brief (the instruction the model sees) and answer extraction |
| `../acm/bcp_retrieval.py` | turns search results into what the agent sees (previews, document cap) |
| `../acm/bin/bcp_search`, `../acm/bin/bcp_get_document` | the two commands the agent calls |
| `local_env.py` | runs the agent's commands with `bash` in the question's working directory |
| `grade_bcp.py` | grades the answers with an LLM judge |

The agent's commands run with the permissions of the user who starts the runner. Run it inside
a container or VM if that matters to you.

## Setup

```bash
git clone https://github.com/facebookresearch/context-language-models.git && cd context-language-models
python3.12 -m venv .venv && . .venv/bin/activate
pip install -e ".[hf]" requests huggingface_hub pyarrow

# Search service (can be a separate environment): FAISS on the CPU, encoder on a GPU
pip install faiss-cpu sentence-transformers torch pyarrow numpy

# Questions, corpus and index (about 3.4 GB)
python clm/clm_harness/deep_research_tools/browsecomp_plus/prepare_data.py --out bcp_data
```

`prepare_data.py` reads only the question, answer and id columns of `Tevatron/browsecomp-plus`
and decrypts them as described on the dataset card. Please do not publish the decrypted questions
or answers. It also downloads `Tevatron/browsecomp-plus-corpus` and the `qwen3-embedding-8b`
files of `Tevatron/browsecomp-plus-indexes`, at pinned revisions.

You also need [SGLang](https://github.com/sgl-project/sglang) for the model and
[vLLM](https://github.com/vllm-project/vllm) for the judge (or any OpenAI-compatible server).

## Run

**1. Serve the model** (Qwen3.6-27B on one H200):

```bash
python -m sglang.launch_server --model-path Qwen/Qwen3.6-27B --served-model-name qwen36-27b \
  --host 127.0.0.1 --port 30000 --tp-size 1 --mem-fraction-static 0.75 \
  --context-length 65536 --chunked-prefill-size 512 --tool-call-parser qwen3_coder
```

No reasoning parser is set, so the model's thinking stays in the message content.
`--mem-fraction-static 0.75` leaves room on the same GPU for the search service's query encoder
(about 16 GB).

**2. Run the questions.** `run_bcp.sh` starts `../search_server.py` on 127.0.0.1, waits until it is
ready, runs one runner process per shard and stops the service at the end:

```bash
API_BASE=http://127.0.0.1:30000/v1 DATA_DIR=bcp_data OUT=runs/bcp_clm NUM_SHARDS=6 \
  clm/clm_harness/deep_research_tools/browsecomp_plus/run_bcp.sh
```

Each runner process works on one question at a time. Finished questions are skipped, so
rerunning the same command resumes a run; questions whose episode crashed (status `error`, for
example because the model server went away) are run again. `run_bcp.sh --help` lists all
variables; the main ones:

| variable | default | |
|---|---|---|
| `API_BASE` | required | model server, ending in `/v1` |
| `MODEL` | `openai/qwen36-27b` | litellm name of the served model |
| `TOKENIZER` | `Qwen/Qwen3.6-27B` | counts the context budget |
| `EXACT_BUDGET_COUNTING` | `0` | set to `1` to count budget tokens on the full prompt rendered via the model's Jinja chat template + tool schema (disables `tok_ratio` scaling) |
| `CHAT_TEMPLATE` | empty | optional `.jinja` template path matching the server's `--chat-template` (implies `EXACT_BUDGET_COUNTING=1`) |
| `PRESERVE_THINKING` | `0` | set to `1` to pass `chat_template_kwargs.preserve_thinking=True`, keeping earlier `<think>` blocks across `role="user"` budget nudges |
| `DATA_DIR`, `QUESTIONS` | `./bcp_data`, `$DATA_DIR/questions.json` | output of `prepare_data.py` |
| `QID_FILE` | all questions | run only these question ids |
| `OUT` | `./runs/bcp_clm` | results, trajectories, logs |
| `NUM_SHARDS`, `PROCS`, `FIRST_SHARD` | 8, `NUM_SHARDS`, 0 | this invocation runs shards `FIRST_SHARD` .. `FIRST_SHARD+PROCS-1` |
| `PYTHON`, `SEARCH_PYTHON` | `python3`, `$PYTHON` | environments of the runner and of the search service |
| `BCP_SEARCH_URL` | empty | use a running search service instead of starting one |
| `EMBED_MODEL` | `Qwen/Qwen3-Embedding-8B` | query encoder (Hugging Face id or local directory) |

To spread the run over several GPUs, start one model server and one copy of `run_bcp.sh` per GPU,
with the same `OUT` and `NUM_SHARDS` and a different shard range on each. For example, with a
Slurm array of 8 tasks: `NUM_SHARDS=48 PROCS=6 FIRST_SHARD=$((SLURM_ARRAY_TASK_ID * 6))`.

**Optional: exact rendered-prompt budget counting and `preserve_thinking`.** Both options are off by
default so the released setup stays reproducible. Enabling `EXACT_BUDGET_COUNTING=1` and
`PRESERVE_THINKING=1` keeps prior `<think>` blocks across `role="user"` budget nudges and aligns
local budget counting with served `prompt_tokens`. `Qwen/Qwen3.6-27B`'s stock `chat_template.jinja`
already supports `preserve_thinking` natively. For `Qwen/Qwen3.5-9B`, its stock template strips
thinking on or before `ns.last_query_index`; copy `chat_template.jinja`, update that guard line to
match Qwen3.6, and pass the patched file to both the server (`--chat-template`) and `CHAT_TEMPLATE`:

```diff
-        {%- if loop.index0 > ns.last_query_index %}
+        {%- if (preserve_thinking is defined and preserve_thinking is true) or (loop.index0 > ns.last_query_index) %}
```

**3. Serve the judge** (Qwen3.5-27B), once the run has finished:

```bash
vllm serve Qwen/Qwen3.5-27B --served-model-name qwen35-27b-judge --host 127.0.0.1 --port 8001 \
  --max-model-len 65536 --language-model-only --enable-prefix-caching
```

**4. Grade:**

```bash
python clm/clm_harness/deep_research_tools/browsecomp_plus/grade_bcp.py --results runs/bcp_clm/results/strict \
  --questions bcp_data/questions.json --judge-endpoint http://127.0.0.1:8001/v1 \
  --judge-model qwen35-27b-judge --out runs/bcp_clm/eval
```

The summary (`runs/bcp_clm/eval/summary.json`) gives `correct` and `accuracy_pct` over all 830
questions. Check that `judge_failed` and `judge_unparsed` are 0; otherwise fix the judge and grade
again.

## Cost

On H200 GPUs, one GPU with 6 runner processes finishes about 104 questions in 3 hours. The
830 questions took about 23 GPU-hours (8 GPUs for about 3 hours each); grading took about half
an hour on one GPU. A question takes 8 minutes on average (at most about 50 minutes).

## Settings

| | |
|---|---|
| model | Qwen3.6-27B, served as above |
| context budget | 28,672 prompt tokens (32,768 minus 4,096 output tokens), reserve 2,048 |
| task steps | 100 (LM-call cap 224) |
| output tokens per call | 4,096 |
| sampling | temperature 0.7, top_p 0.95 |
| over the limit | roll back and ask the model to compact, up to 6 times |
| edit gate | shrink: an edit to the context file must make it smaller |
| nudges | at 25 / 50 / 75 % of the budget, and on every turn above 90 % |
| observation cap | 60,000 characters |
| command timeout | 120 s |
| attempts | 1 per question |

These are the values of [`configs/bcp.yaml`](../../configs/bcp.yaml);
`clm/tests/test_bcp.py` checks that the two agree.

**Search tools.** `bcp_search "<query>"` returns the top 10 documents as
`[i] docid=<id> score=<s>` followed by a preview: the first 512 tokens of a document not shown
before in the episode, or the first 128 tokens of one already shown, with a note that the full
text is available. `bcp_get_document <docid>` returns `docid=<id>` and the document text. The
service returns at most the first 30,000 characters of a document, and the text is cut to 8,192
tokens. Previews and caps are counted with the Qwen3 tokenizer (`Qwen/Qwen3-0.6B`). This format
follows the BrowseComp-Plus tools of the
[ACM code base](https://github.com/lixiaochuan2020/agentic-context-management).

**Grading.** The judge gets the BrowseComp grading template with the question, the correct answer
and the agent's response, at temperature 0. Only questions whose episode ended with the submit
command and whose answer file is not empty are judged; every other question counts as incorrect.
The accuracy is over all 830 questions.

## Outputs

Per question, in `OUT`:

- `results/strict/run_<id>.json`: status, extracted answer, full response, retrieved document
  ids, numbers of searches and document reads, token usage and the agent settings
- `results/lenient/run_<id>.json`: the same, with status `complete` whenever an answer was written
- `traj/<id>/`: `ClmAgent`'s logs (`trajectory.json`, `usage.json`, `context_snapshots/`, ...)
- `logs/`: search service and runner logs
