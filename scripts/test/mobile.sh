#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../mobile"

pnpm install --frozen-lockfile
status=0
pnpm exec jest --ci || status=1
pnpm exec tsc --noEmit || status=1
exit $status
