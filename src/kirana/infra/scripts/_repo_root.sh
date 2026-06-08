# Shared repo paths for infra scripts (source from scripts/*.sh).
# Override before sourcing: export REPO_ROOT=/path/to/linter_polygon_jmlc
_LIB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "$_LIB_DIR/../../../.." && pwd)}"
ENV_FILE="${REPO_ROOT}/.env"
