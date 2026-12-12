#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# Run ClmAgent on BrowseComp-Plus: one episode per question, PROCS runner processes in parallel.
#
#   API_BASE=http://127.0.0.1:30000/v1 DATA_DIR=bcp_data OUT=runs/bcp_clm \
#     clm/clm_harness/deep_research_tools/browsecomp_plus/run_bcp.sh
#
# Unless BCP_SEARCH_URL is set, the script starts ../search_server.py on 127.0.0.1 first and
# stops it at the end. Finished questions are skipped, so rerunning resumes a run.
# Grade afterwards with grade_bcp.py (see README.md).
#
# Environment (default in brackets):
#   API_BASE        OpenAI-compatible base URL of the served model, ending in /v1 (required)
#   MODEL           litellm model name [openai/qwen36-27b]
#   TOKENIZER       tokenizer of the served model, counts the context budget [Qwen/Qwen3.6-27B]
#   EXACT_BUDGET_COUNTING  render full prompt via chat_template for exact budget counting: 1 or 0 [0]
#   CHAT_TEMPLATE   optional .jinja chat template matching server --chat-template [empty]
#   PRESERVE_THINKING  send chat_template_kwargs.preserve_thinking=True: 1 or 0 [0]
#   DATA_DIR        directory written by prepare_data.py [./bcp_data]
#   QUESTIONS       question file [$DATA_DIR/questions.json]
#   QID_FILE        file of question ids to run, whitespace separated [all questions]
#   OUT             output directory [./runs/bcp_clm]
#   NUM_SHARDS      number of shards the questions are split into [8]
#   PROCS           runner processes of this invocation, one shard each [$NUM_SHARDS]
#   FIRST_SHARD     first shard of this invocation [0]; e.g. SLURM_ARRAY_TASK_ID * PROCS
#   PYTHON          Python with this repository installed [python3]
#   BCP_SEARCH_URL  base URL of a running search service [empty: start one here]
#   SEARCH_PYTHON   Python with the search server's requirements [$PYTHON]
#   EMBED_MODEL     query encoder of the search service [Qwen/Qwen3-Embedding-8B]
#   SEARCH_TIMEOUT  seconds to wait for the search service [1800]
set -uo pipefail

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then sed -n '8,35p' "$0"; exit 0; fi
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

: "${API_BASE:?set API_BASE to the model server, e.g. http://127.0.0.1:30000/v1}"
MODEL=${MODEL:-openai/qwen36-27b}
TOKENIZER=${TOKENIZER:-Qwen/Qwen3.6-27B}
EXACT_BUDGET_COUNTING=${EXACT_BUDGET_COUNTING:-0}
CHAT_TEMPLATE=${CHAT_TEMPLATE:-}
PRESERVE_THINKING=${PRESERVE_THINKING:-0}
DATA_DIR=${DATA_DIR:-$PWD/bcp_data}
QUESTIONS=${QUESTIONS:-$DATA_DIR/questions.json}
QID_FILE=${QID_FILE:-}
OUT=${OUT:-$PWD/runs/bcp_clm}
NUM_SHARDS=${NUM_SHARDS:-8}
PROCS=${PROCS:-$NUM_SHARDS}
FIRST_SHARD=${FIRST_SHARD:-0}
PYTHON=${PYTHON:-python3}
BCP_SEARCH_URL=${BCP_SEARCH_URL:-}
SEARCH_PYTHON=${SEARCH_PYTHON:-$PYTHON}
EMBED_MODEL=${EMBED_MODEL:-Qwen/Qwen3-Embedding-8B}
SEARCH_TIMEOUT=${SEARCH_TIMEOUT:-1800}

log() { echo "[$(date -u +%FT%TZ)] $*"; }
[[ -f "$QUESTIONS" ]] || { log "FATAL: no question file $QUESTIONS (run prepare_data.py)"; exit 2; }
(( FIRST_SHARD + PROCS <= NUM_SHARDS )) || { log "FATAL: shards $FIRST_SHARD..$((FIRST_SHARD+PROCS-1)) exceed NUM_SHARDS=$NUM_SHARDS"; exit 2; }
mkdir -p "$OUT/logs"
export OPENAI_API_KEY=${OPENAI_API_KEY:-none}
export LITELLM_LOCAL_MODEL_COST_MAP=True TOKENIZERS_PARALLELISM=false
export no_proxy="127.0.0.1,localhost${no_proxy:+,$no_proxy}" NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}"

SEARCH_PID=""; RUNNER_PIDS=()
cleanup() {
  local p; for p in "${RUNNER_PIDS[@]}" $SEARCH_PID; do kill "$p" 2>/dev/null; done
  wait 2>/dev/null; true
}
trap cleanup EXIT INT TERM

# 1. The model server must generate (a listing in /v1/models alone does not show that).
SERVED=${MODEL#*/}
log "model server $API_BASE, models: $(curl -s -m 30 "$API_BASE/models" | tr -d '\n' | cut -c1-300)"
for attempt in 1 2 3; do
  reply=$(curl -s -m 300 -w '\nHTTP %{http_code}' "$API_BASE/chat/completions" -H 'Content-Type: application/json' \
    -d "{\"model\":\"$SERVED\",\"max_tokens\":8,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}")
  [[ "${reply##*HTTP }" == 200 ]] && break
  log "chat completion attempt $attempt failed: $(echo "$reply" | tr -d '\n' | cut -c1-300)"
  (( attempt == 3 )) && { log "FATAL: $SERVED at $API_BASE does not answer a chat completion"; exit 3; }
  sleep 10
done

# 2. Search service.
if [[ -z "$BCP_SEARCH_URL" ]]; then
  SEARCH_LOG="$OUT/logs/search_server-shard$FIRST_SHARD.log"   # one per invocation sharing OUT
  URL_FILE="$OUT/logs/search-shard$FIRST_SHARD.url"; rm -f "$URL_FILE"
  OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} "$SEARCH_PYTHON" "$HERE/../search_server.py" --data-dir "$DATA_DIR" \
    --embed-model "$EMBED_MODEL" --host 127.0.0.1 --port 0 --url-file "$URL_FILE" \
    > "$SEARCH_LOG" 2>&1 &
  SEARCH_PID=$!
  log "search server pid $SEARCH_PID, log $SEARCH_LOG"
  for (( t = 0; t < SEARCH_TIMEOUT; t += 5 )); do
    [[ -s "$URL_FILE" ]] && break
    kill -0 "$SEARCH_PID" 2>/dev/null || { log "FATAL: search server exited"; tail -20 "$SEARCH_LOG"; exit 4; }
    sleep 5
  done
  [[ -s "$URL_FILE" ]] || { log "FATAL: search server not ready after $SEARCH_TIMEOUT s"; exit 4; }
  BCP_SEARCH_URL=$(head -1 "$URL_FILE")
fi
curl -sf -m 120 -X POST "$BCP_SEARCH_URL/search" -H 'Content-Type: application/json' \
  -d '{"query":"board game museum","k":10}' | grep -q '"docid"' \
  || { log "FATAL: search service at $BCP_SEARCH_URL returns no results"; exit 4; }
log "search service $BCP_SEARCH_URL"

# 3. Runners: shards FIRST_SHARD .. FIRST_SHARD+PROCS-1 of NUM_SHARDS.
QID_ARGS=(); [[ -n "$QID_FILE" ]] && QID_ARGS=(--qid-file "$QID_FILE")
EXTRA_ARGS=()
case "${EXACT_BUDGET_COUNTING,,}" in
  0|false|no|off|"") ;;
  1|true|yes|on)     EXTRA_ARGS+=(--exact-budget-counting) ;;
  *) log "FATAL: EXACT_BUDGET_COUNTING must be 1/0/true/false, got $EXACT_BUDGET_COUNTING"; exit 2 ;;
esac
[[ -n "$CHAT_TEMPLATE" ]] && EXTRA_ARGS+=(--budget-chat-template "$CHAT_TEMPLATE")
case "${PRESERVE_THINKING,,}" in
  0|false|no|off|"") ;;
  1|true|yes|on)     EXTRA_ARGS+=(--preserve-thinking) ;;
  *) log "FATAL: PRESERVE_THINKING must be 1/0/true/false, got $PRESERVE_THINKING"; exit 2 ;;
esac
for (( s = FIRST_SHARD; s < FIRST_SHARD + PROCS; s++ )); do
  OMP_NUM_THREADS=1 "$PYTHON" "$HERE/run_bcp_clm.py" --endpoint "$API_BASE" --model "$MODEL" \
    --search-url "$BCP_SEARCH_URL" --questions "$QUESTIONS" "${QID_ARGS[@]}" --out "$OUT" \
    --budget-tokenizer "$TOKENIZER" "${EXTRA_ARGS[@]}" --shard "$s" --num-shards "$NUM_SHARDS" \
    > "$OUT/logs/runner-shard$s.log" 2>&1 &
  RUNNER_PIDS+=($!)
done
log "started $PROCS runner(s), shards $FIRST_SHARD..$((FIRST_SHARD + PROCS - 1)) of $NUM_SHARDS; logs in $OUT/logs"
rc=0
for p in "${RUNNER_PIDS[@]}"; do wait "$p" || rc=1; done
RUNNER_PIDS=()
log "runners done (rc=$rc); results: $(ls "$OUT/results/strict" 2>/dev/null | wc -l) in $OUT/results/strict"
exit $rc
