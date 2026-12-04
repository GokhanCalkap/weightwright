#!/usr/bin/env bash
# Run `ww campaign ...` for one campaign from its editor workspace (called by the workspace's ww.cmd, in WSL).
# Usage: ww-campaign.sh CAMPAIGN_ID WORKSPACE_DIR [campaign arguments...]
set -euo pipefail
CAMPAIGN="$1"
WORKSPACE="$2"
shift 2
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="$HOME/.local/bin:$PATH"
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/weightwright"
export UV_LINK_MODE=copy
export WW_CAMPAIGN="$CAMPAIGN"
cd "$WORKSPACE"
exec uv run --project "$REPO" --frozen --extra gpu ww campaign "$@"
