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
# ADR 0001 の例外（docs/decisions/0001-no-external-deps.md「例外: rayon」）だけを許可する。
allowed="rayon rayon-core crossbeam-deque crossbeam-epoch crossbeam-utils either"
bad="$(
    awk -v allowed="$allowed" '
        /^name = "/ { name = $3; gsub(/"/, "", name) }
        /^source = / {
            found = 0
            n = split(allowed, a, " ")
            for (i = 1; i <= n; i++) if (a[i] == name) found = 1
            if (!found) print name
        }
    ' Cargo.lock | sort -u
)"
if [ -n "$bad" ]; then
    echo "error: Cargo.lock に ADR 0001 の例外以外の外部依存が含まれています:" >&2
    echo "$bad" >&2
    exit 1
fi

echo "ok: Cargo.lock はワークスペース内のクレートと ADR 0001 の例外（rayon）だけで構成されています"
