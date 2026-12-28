#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"

make_env numpy pydantic pydantic-settings pyyaml python-dotenv rich httpx \
  'fastapi[standard]' dependency-injector pyfiglet

PYTHONPATH=server:. python -m unittest server/tests/test_*.py
