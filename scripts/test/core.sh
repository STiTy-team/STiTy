#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"

make_env numpy pydantic pydantic-settings pyyaml python-dotenv rich httpx torch pytest pytest-asyncio

status=0
python -m unittest -v $(git ls-files 'core/**/_test_*.py') || status=1
python -m pytest -q -ra $(git ls-files 'core/**/test_*.py') || status=1
exit $status
