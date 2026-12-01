#!/usr/bin/env bash
# CPU / INT8 / Vulkan のマイクロベンチマークをまとめて実行する。
#
# 使い方:
#   ./scripts/bench.sh            # CPU と INT8
#   ./scripts/bench.sh --vulkan   # Vulkan も実行（GPU とドライバが必要）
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

echo "== CPU matmul (f32) =="
cargo run --release -p nexyra-backend-cpu --example matmul_bench_cpu

echo "== CPU INT8 =="
cargo run --release -p nexyra-backend-cpu --example int8_bench

if [ "${1:-}" = "--vulkan" ]; then
    echo "== Vulkan matmul (f32) =="
    cargo run --release -p nexyra-backend-vulkan --example matmul_bench
    echo "== Vulkan add =="
    cargo run --release -p nexyra-backend-vulkan --example add_bench
    echo "== Vulkan add_batch =="
    cargo run --release -p nexyra-backend-vulkan --example add_batch_bench
fi
