#!/usr/bin/env bash
# Cargo.lock に外部依存（レジストリ・git）が無いことを検査する。
# 方針: docs/decisions/0001-no-external-deps.md
set -euo pipefail

cd "$(dirname "$0")/.."

if [ ! -f Cargo.lock ]; then
    echo "error: Cargo.lock がありません。先に cargo generate-lockfile を実行してください。" >&2
    exit 1
fi

# ワークスペース内のクレートは source を持たない。
if grep -q '^source = ' Cargo.lock; then
    echo "error: Cargo.lock に外部依存が含まれています:" >&2
    grep -B 2 '^source = ' Cargo.lock >&2
    exit 1
fi

echo "ok: Cargo.lock はワークスペース内のクレートだけで構成されています"
