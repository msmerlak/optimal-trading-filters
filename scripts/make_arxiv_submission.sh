#!/usr/bin/env bash
# Build and verify arxiv/optimal-trading-filters-arxiv.zip.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec python3 "$ROOT/arxiv/package.py"
