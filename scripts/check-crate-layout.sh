#!/usr/bin/env bash
# crates/ の構成が docs/crates.md と README.md に載っているか検査する。
set -euo pipefail

cd "$(dirname "$0")/.."

fail=0

for dir in crates/*/; do
    dir="${dir%/}"
    name="$(basename "$dir")"

    if [ ! -f "$dir/Cargo.toml" ]; then
        echo "error: $dir/Cargo.toml がありません" >&2
        fail=1
        continue
    fi

    if [ ! -f "$dir/src/lib.rs" ] && [ ! -f "$dir/src/main.rs" ]; then
        echo "error: $dir に src/lib.rs も src/main.rs もありません" >&2
        fail=1
    fi

    if ! grep -q "^name = \"$name\"$" "$dir/Cargo.toml"; then
        echo "error: $dir/Cargo.toml の package.name がディレクトリ名と一致しません" >&2
        fail=1
    fi

    if ! grep -q "\`$name\`" docs/crates.md; then
        echo "error: $name が docs/crates.md に記載されていません" >&2
        fail=1
    fi
done

if [ "$fail" -ne 0 ]; then
    exit 1
fi

echo "ok: crates/ の構成は docs/crates.md と一致しています"
