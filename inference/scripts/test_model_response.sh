#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   ./scripts/test_model_response.sh
#   ./scripts/test_model_response.sh --prompt "What is 2+2?"
#   ./scripts/test_model_response.sh --no-history
#   echo "Summarize this in one sentence." | ./scripts/test_model_response.sh
#   INFERENCE_URL=http://gpu-host:9990 ./scripts/test_model_response.sh
#   LLAMA_PORT=9990 ./scripts/test_model_response.sh

TIMEOUT_SEC="${TIMEOUT_SEC:-30}"
LLAMA_PORT="${LLAMA_PORT:-9990}"
INFERENCE_URL="${INFERENCE_URL:-http://localhost:${LLAMA_PORT}}"
REQUEST_URL="${INFERENCE_URL%/}/v1/chat/completions"

SYSTEM_PROMPT="${TEST_SYSTEM_PROMPT:-You are a concise test assistant.}"
DEFAULT_PROMPT="${TEST_PROMPT:-Reply with exactly: OK}"
MAX_TOKENS="${TEST_MAX_TOKENS:-128}"
USE_HISTORY=1
PROMPT=""

print_usage() {
  echo "Usage: $0 [--prompt \"your prompt\"] [--no-history]"
  echo "Modes:"
  echo "  - No prompt: interactive chat mode"
  echo "  - --prompt or stdin: one-shot mode"
  echo "Environment:"
  echo "  - INFERENCE_URL / LLAMA_PORT"
  echo "  - TIMEOUT_SEC"
  echo "  - TEST_MAX_TOKENS"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -p|--prompt)
      if [[ $# -lt 2 ]]; then
        echo "FAIL: --prompt requires a value"
        exit 1
      fi
      PROMPT="$2"
      shift 2
      ;;
    --no-history)
      USE_HISTORY=0
      shift
      ;;
    -h|--help)
      print_usage
      exit 0
      ;;
    *)
      echo "FAIL: unknown argument '$1'"
      print_usage
      exit 1
      ;;
  esac
done

ONE_SHOT=0
if [[ -p /dev/stdin ]]; then
  STDIN_PROMPT="$(cat)"
  if [[ -n "${STDIN_PROMPT}" ]]; then
    PROMPT="${STDIN_PROMPT}"
    ONE_SHOT=1
  fi
fi

if [[ -n "${PROMPT}" ]]; then
  ONE_SHOT=1
fi

append_message_json() {
  local messages_json="$1"
  local role="$2"
  local content="$3"
  CURRENT_MESSAGES="${messages_json}" MESSAGE_ROLE="${role}" MESSAGE_CONTENT="${content}" python3 - <<'PY'
import json
import os

messages = json.loads(os.environ["CURRENT_MESSAGES"])
messages.append({"role": os.environ["MESSAGE_ROLE"], "content": os.environ["MESSAGE_CONTENT"]})
print(json.dumps(messages))
PY
}

build_payload() {
  local messages_json="$1"
  SYSTEM_PROMPT_VALUE="${SYSTEM_PROMPT}" \
  MESSAGES_JSON_VALUE="${messages_json}" \
  TEST_MAX_TOKENS_VALUE="${MAX_TOKENS}" \
  python3 - <<'PY'
import json
import os

system_prompt = os.environ["SYSTEM_PROMPT_VALUE"]
messages = json.loads(os.environ["MESSAGES_JSON_VALUE"])
max_tokens = int(os.environ["TEST_MAX_TOKENS_VALUE"])
payload = {
    "messages": [
        {"role": "system", "content": system_prompt},
        *messages,
    ],
    "max_tokens": max_tokens,
    "temperature": 0,
}
print(json.dumps(payload))
PY
}

request_model() {
  local user_input="$1"
  local local_messages
  local payload
  local tmp_response
  local http_code
  local model_reply

  if [[ "${USE_HISTORY}" -eq 1 ]]; then
    MESSAGES_JSON="$(append_message_json "${MESSAGES_JSON}" "user" "${user_input}")"
    local_messages="${MESSAGES_JSON}"
  else
    local_messages="$(append_message_json "[]" "user" "${user_input}")"
  fi

  payload="$(build_payload "${local_messages}")"
  tmp_response="$(mktemp)"
  http_code="$(
    curl -sS -m "${TIMEOUT_SEC}" \
      -o "${tmp_response}" \
      -w "%{http_code}" \
      -H "Content-Type: application/json" \
      -X POST "${REQUEST_URL}" \
      -d "${payload}"
  )"

  if [[ "${http_code}" != "200" ]]; then
    echo "FAIL: inference HTTP status ${http_code}" >&2
    echo "--- Response body ---" >&2
    cat "${tmp_response}" >&2
    rm -f "${tmp_response}"
    return 1
  fi

  model_reply="$(
    python3 - <<'PY' "${tmp_response}"
import json
import sys

path = sys.argv[1]
try:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
except Exception:
    print("")
    sys.exit(0)

choices = data.get("choices") or []
if not choices:
    print("")
    sys.exit(0)

message = choices[0].get("message") or {}
content = message.get("content", "")
if isinstance(content, str):
    print(content.strip())
else:
    print(str(content).strip())
PY
  )"
  rm -f "${tmp_response}"

  if [[ -z "${model_reply}" ]]; then
    echo "FAIL: empty or malformed model response" >&2
    return 1
  fi

  if [[ "${USE_HISTORY}" -eq 1 ]]; then
    MESSAGES_JSON="$(append_message_json "${MESSAGES_JSON}" "assistant" "${model_reply}")"
  fi

  printf '%s\n' "${model_reply}"
}

MESSAGES_JSON="[]"

echo "Inference URL: ${REQUEST_URL}"
if [[ "${USE_HISTORY}" -eq 1 ]]; then
  echo "History: enabled"
else
  echo "History: disabled"
fi

if [[ "${ONE_SHOT}" -eq 1 ]]; then
  if [[ -z "${PROMPT}" ]]; then
    PROMPT="${DEFAULT_PROMPT}"
  fi
  echo "You> ${PROMPT}"
  MODEL_REPLY="$(request_model "${PROMPT}")"
  echo "Model> ${MODEL_REPLY}"
  exit 0
fi

echo "Interactive mode. Type 'exit', 'quit', or ':q' to leave."

while true; do
  read -r -p "You> " USER_INPUT || break
  case "${USER_INPUT}" in
    exit|quit|:q)
      break
      ;;
  esac

  if [[ -z "${USER_INPUT// }" ]]; then
    continue
  fi

  if ! MODEL_REPLY="$(request_model "${USER_INPUT}")"; then
    continue
  fi
  echo "Model> ${MODEL_REPLY}"
done
