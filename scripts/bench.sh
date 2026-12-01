#!/usr/bin/env bash
# CPU / INT8 / GPU（Vulkan・Level Zero）のマイクロベンチマークをまとめて実行する。
#
# 使い方:
#   ./scripts/bench.sh              # CPU と INT8
#   ./scripts/bench.sh --vulkan     # Vulkan も実行（GPU とドライバが必要）
#   ./scripts/bench.sh --levelzero  # Level Zero も実行（Intel GPU とドライバが必要）
#   ./scripts/bench.sh --hip        # HIP も実行（ROCm と NEXYRA_HIP_HSACO が必要）
#   ./scripts/bench.sh --gpu        # Vulkan と Level Zero の両方
set -euo pipefail

cd "$(dirname "$0")/.."

run_vulkan=false
run_levelzero=false
run_hip=false
for arg in "$@"; do
    case "$arg" in
        --vulkan) run_vulkan=true ;;
        --levelzero) run_levelzero=true ;;
        --hip) run_hip=true ;;
        --gpu) run_vulkan=true; run_levelzero=true ;;
        *)
            echo "error: unknown option: $arg" >&2
            exit 2
            ;;
    esac
done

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

if $run_vulkan; then
    echo "== Vulkan matmul (f32) =="
    cargo run --release -p nexyra-backend-vulkan --example matmul_bench
    echo "== Vulkan add =="
    cargo run --release -p nexyra-backend-vulkan --example add_bench
    echo "== Vulkan add_batch =="
    cargo run --release -p nexyra-backend-vulkan --example add_batch_bench
    echo "== Vulkan add vs add_vec4 =="
    cargo run --release -p nexyra-backend-vulkan --example add_vec4_bench
    echo "== Vulkan matmul BK =="
    cargo run --release -p nexyra-backend-vulkan --example matmul_bk_bench
    echo "== CPU vs Vulkan =="
    cargo run --release -p nexyra-backend-vulkan --example compare_bench
fi

if $run_levelzero; then
    echo "== Level Zero matmul (f32) =="
    cargo run --release -p nexyra-backend-levelzero --example matmul_bench
    echo "== Level Zero add =="
    cargo run --release -p nexyra-backend-levelzero --example add_bench
fi

if $run_hip; then
    if [ -z "${NEXYRA_HIP_HSACO:-}" ]; then
        echo "== HIP matmul (skipped: NEXYRA_HIP_HSACO is not set) =="
    else
        echo "== HIP matmul (f32) =="
        cargo run --release -p nexyra-backend-hip --example hsaco_matmul_bench -- \
            "$NEXYRA_HIP_HSACO"
    fi
fi
