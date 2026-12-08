#!/usr/bin/env bash
# Start our day agent on the shared SURF bus with B's bridge (part_b). Mac/Linux.
# Needs: the tenant stack (cltl-apps-tenant) running with the same tenant id, and llama-server on port 8080.
#
# Usage (from anywhere):
#   scripts/start_bridge.sh                      # tenant group3, config/custom_server.config
#   scripts/start_bridge.sh --tenant group3damla --no-qwen # own tenant (must match custom.config), no photo descriptions
#   scripts/start_bridge.sh --config ~/Downloads/custom_server.config
#
# Results go to runs/<scenario id>/ in this repo (git-ignored).
# The course custom_server.config is git-ignored too: keep it in config/ or pass --config.
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
CONFIG="$REPO/config/custom_server.config"
TENANT="group3"
ASK_QWEN=1
while [ $# -gt 0 ]; do
  case "$1" in
    --config) CONFIG="$2"; shift 2 ;;
    --tenant) TENANT="$2"; shift 2 ;;
    --no-qwen) ASK_QWEN=0; shift ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

if [ ! -f "$CONFIG" ]; then
  echo "Course config not found: $CONFIG (copy custom_server.config into config/ or pass --config)" >&2
  exit 1
fi
CLTL_AMQP_URL="$(sed -n 's/^server:[[:space:]]*\([^[:space:]]*\).*/\1/p' "$CONFIG" | head -1)"
CLTL_STORAGE_URL="$(sed -n 's/^storage_url:[[:space:]]*\([^[:space:]]*\).*/\1/p' "$CONFIG" | head -1)"
export CLTL_AMQP_URL CLTL_STORAGE_URL
export CLTL_TENANT="$TENANT"
export CLTL_CHATUI_URL="http://localhost:8003/chatui"
export PYTHONPATH="$REPO/src"

# Qwen photo descriptions are optional. Without them the agent asks about the photo instead.
if [ "$ASK_QWEN" = 1 ] && [ -z "${DASHSCOPE_API_KEY:-}" ]; then
  read -r -s -p "Qwen key from Steven (Enter to skip): " DASHSCOPE_API_KEY; echo
  if [ -n "$DASHSCOPE_API_KEY" ] && [ -z "${QWEN_BASE_URL:-}" ]; then
    read -r -p "Qwen base URL from Steven: " QWEN_BASE_URL
  fi
  export DASHSCOPE_API_KEY QWEN_BASE_URL
fi

cd "$REPO"
echo "Tenant: $CLTL_TENANT   Results: $REPO/runs"
exec "$REPO/.venv/bin/python" -u -m part_b robot \
  --agent cltl.day_agent.robot_agent:RobotDayAgent --mode live --runs "$REPO/runs"
