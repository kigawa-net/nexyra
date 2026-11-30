#!/usr/bin/env bash
# ローカルで CI と同じ検査を実行する。
#
# GitHub Actions は kigawa-net org のリポジトリで無効化されているため、
# マージ前はこのスクリプトを手元で実行する。
set -euo pipefail

cd "$(dirname "$0")/.."

if ! command -v cargo >/dev/null 2>&1; then
    if [ -x "$HOME/.cargo/bin/cargo" ]; then
        PATH="$HOME/.cargo/bin:$PATH"
    else
        echo "error: cargo が見つかりません" >&2
        exit 1
    fi
fi

cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo build --workspace
./scripts/check-no-external-deps.sh
./scripts/check-crate-layout.sh

echo "ok: all checks passed"
