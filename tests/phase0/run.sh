#!/usr/bin/env bash
# usage: run.sh <claude|opencode> <run-label>     (OC_CONFIG=<file> picks an opencode config; default cfg/opencode.json)
# Fresh toy-repo copy per run; records pass/fail, wall time and vLLM token/cache deltas.
set -u
S=$(cd "$(dirname "$0")" && pwd); H=$1; L=$2
KEY=$(cat ${CODE_ON_TEST_KEY_FILE:-$S/apikey}); BASE=http://127.0.0.1:8011
R=${CODE_ON_TEST_RUNS:-$S/runs}; ST=${CODE_ON_TEST_STATE:-$S/state}
W=$R/$H-$L; rm -rf "$W"; mkdir -p "$W"; cp $S/toy/*.py "$W/"
TASK="The unit test in this directory fails. Run 'python3 -m unittest' to see the failure, fix the bug in calc.py, then rerun the tests to confirm they all pass."
metric() { curl -s -H "Authorization: Bearer $KEY" $BASE/metrics | awk -v m="$1" '$1 ~ "^"m"(\\{|$)" {s+=$2} END {printf "%d", s}'; }
snap() { echo "$(metric vllm:prompt_tokens_total) $(metric vllm:generation_tokens_total) $(metric vllm:prefix_cache_queries_total) $(metric vllm:prefix_cache_hits_total) $(metric vllm:request_success_total)"; }
read p0 g0 q0 h0 r0 <<<"$(snap)"
t0=$(date +%s)
case $H in
  claude)
    export CLAUDE_CONFIG_DIR=$ST/claude; mkdir -p $CLAUDE_CONFIG_DIR
    ( cd "$W" && ANTHROPIC_BASE_URL=$BASE ANTHROPIC_AUTH_TOKEN=$KEY ANTHROPIC_API_KEY= \
      ANTHROPIC_DEFAULT_HAIKU_MODEL=qwen3-4b ANTHROPIC_DEFAULT_SONNET_MODEL=qwen3-4b ANTHROPIC_DEFAULT_OPUS_MODEL=qwen3-4b \
      CLAUDE_CODE_MAX_OUTPUT_TOKENS=4096 CLAUDE_CODE_MAX_CONTEXT_TOKENS=32768 \
      CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 DISABLE_TELEMETRY=1 \
      timeout 600 claude -p "$TASK" --model qwen3-4b --setting-sources "" --strict-mcp-config \
        --permission-mode acceptEdits --allowedTools "Bash(python3:*)" --output-format stream-json --verbose ) > "$W.log" 2>&1 ;;
  opencode)
    # Isolation: opencode also reads ~/.opencode/ and any opencode.json in parent folders of the
    # work dir, so use a private HOME and keep configs (and runs) outside the work dir's ancestors.
    export XDG_CONFIG_HOME=$ST/oc/config XDG_DATA_HOME=$ST/oc/data XDG_STATE_HOME=$ST/oc/state XDG_CACHE_HOME=$ST/oc/cache
    mkdir -p $XDG_CONFIG_HOME $ST/oc/home; export OPENCODE_CONFIG=${OC_CONFIG:-$S/cfg/opencode.json}
    ( cd "$W" && HOME=$ST/oc/home VLLM_KEY=$KEY timeout 600 opencode run -m local/qwen3-4b --format json "$TASK" < /dev/null ) > "$W.log" 2>&1 ;;
esac
rc=$?; t1=$(date +%s)
read p1 g1 q1 h1 r1 <<<"$(snap)"
( cd "$W" && python3 -m unittest -q >/dev/null 2>&1 ) && res=PASS || res=FAIL
hit=$(( q1>q0 ? 100*(h1-h0)/(q1-q0) : 0 ))
echo "$H $L $res rc=$rc wall=$((t1-t0))s requests=$((r1-r0)) prompt_tok=$((p1-p0)) gen_tok=$((g1-g0)) cache_hit=${hit}%" | tee -a $R/results.txt
