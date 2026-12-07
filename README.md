# Nexyra

**Distributed Intelligence from Scratch.**

Nexyra（ネクシラ）は、分散コンピューティングを前提とした独自の大規模言語モデル（LLM）と
ニューラルネットワーク実行基盤です。テンソル演算・自動微分・GPU 演算・分散通信・学習・推論を、
既存の機械学習フレームワークに依存せずスクラッチで実装します。

複数のコンピューターがニューラルネットワークの一部を担当し、協調して 1 つの大規模言語モデルとして
振る舞うことを目指します。名称は Nexus（接続・結合）と Neural（神経回路）に由来します。

> **現在の状態: Phase 6 完了 / Phase 7 進行中**
> Phase 0–6 は完了し、Tokenizer → LM → 学習 → CLI → 生成（KV cache）→
> OpenAI 互換 API（SSE ストリーミング・chat completions）が動きます。
> 分散は TCP トランスポート・多重化・チャンク転送（ACK・再送）・集合通信・
> モジュール配置・2〜4 ランクのデータ並列学習・分散評価・チェックポイント配布と再開まで
> 実装済みです。Phase 6 は Router・MoE・動的計算深度・Expert のトークン転送を実装しました
> （推論・学習への接続は未完了）。Phase 7 は疑似 WAN 遅延での AllReduce 計測と
> 異種 GPU 基盤から着手しています。
> スループットを主指標とする設計方針は
> [ADR 0005](docs/decisions/0005-throughput-first.md) を参照してください。

## 目次

- [設計原則](#設計原則)
- [アーキテクチャ](#アーキテクチャ)
- [クレート構成](#クレート構成)
- [リポジトリ構成](#リポジトリ構成)
- [クイックスタート](#クイックスタート)
- [ビルドとテスト](#ビルドとテスト)
- [依存ポリシー](#依存ポリシー)
- [ロードマップ](#ロードマップ)
- [検証項目](#検証項目)
- [ドキュメント](#ドキュメント)
- [ライセンス](#ライセンス)

## 設計原則

| 原則 | 内容 |
| --- | --- |
| Distributed First | 分散環境を前提とした設計 |
| Throughput First | 集約スループットを最優先し、TTFT は制約として扱う |
| Communication Overlap | 通信を計算で隠し、露出時間を減らす |
| Replicate for Throughput | スループットは複製、容量は分割で稼ぐ |
| Zero External Dependencies | 外部ライブラリへの依存を排除 |
| Decentralized | 中央管理ノードを必須としない |
| Hardware Agnostic | 異なるメーカーの GPU・CPU に対応 |
| Small GPU First | 4〜8 GB の GPU・integrated GPU・CPU だけでも、分割と量子化で動かす |
| Elastic Devices | GPU を実行中に増減でき、差分だけを移動・drain する |
| Modular Architecture | 独立したニューラルモジュール |
| Dynamic Computation | 動的な計算グラフ |
| Fault Tolerance | ノード障害への耐性 |
| Incremental Scaling | 計算資源の段階的な追加 |
| Network Awareness | 通信速度・遅延を考慮した実行 |

## アーキテクチャ

```text
Nexyra LM        言語モデル・文章生成・Tokenizer
Nexyra Neural    ニューラルモジュール・Attention・Router
Nexyra Graph     動的計算グラフ・自動微分
Nexyra Runtime   分散実行・スケジューリング・障害復旧
Nexyra Tensor    テンソル演算・メモリ管理・量子化
Nexyra Compute   CPU・GPU カーネル・デバイス管理
CPU / GPU / Network
```

上部のレイヤほど利用者に近く、下部のレイヤほどハードウェアに近くなります。
クレート間の依存は原則としてこの層の下向きにだけ張ります。分散基盤は複数の層から
利用する横断クレートとして扱います（[docs/architecture.md](docs/architecture.md)）。

### 動的ニューラルグラフ

固定されたレイヤー構造ではなく、入力に応じてニューラルモジュールを動的に接続します。

```text
Input / Tokenizer
  -> Embedding / Backbone
  -> Neural Router（計算グラフを動的に構築）
       -> Node A: Attention
       -> Node B: Reasoning
       -> Node C: Memory
  -> Latent Aggregator（潜在表現の統合）
  -> Reasoning Controller（必要に応じた反復計算）
  -> Decoder / LM Head
```

各モジュール（Embedding・Attention・SSM・FFN・Expert・Memory・Router・Aggregator・
Reasoning・Decoder）は独立しており、物理的に異なるノードへ配置できます。

### 分散方式

| 方式 | 用途 | 優先度 |
| --- | --- | --- |
| Module Parallelism | モジュール単位の分散 | 最優先 |
| Task Parallelism | 計算グラフの並列実行 | 最優先 |
| Expert Parallelism | Expert の分散配置 | 高 |
| Pipeline Parallelism | レイヤー単位の分散 | 高 |
| Data Parallelism | 学習データの分散 | 高 |
| Tensor Parallelism | テンソル演算の分散 | 中 |
| Federated Learning | ノード単位の局所学習 | 将来 |

LAN では細粒度の分散演算を許容し、WAN ではモジュール単位の粗粒度な分散を優先します。
通信仕様は [docs/protocol.md](docs/protocol.md) にまとめています。

## クレート構成

28 個のクレートを責務ごとに並べています。各クレートの責務と依存は
[docs/crates.md](docs/crates.md) を参照してください。分散基盤は単一レイヤーではなく、
複数の層から利用する横断クレート群として扱います（[ADR 0004](docs/decisions/0004-distributed-substrate.md)）。

| レイヤー | クレート | 役割 |
| --- | --- | --- |
| 共通 | `nexyra-core` | 共通型・エラー・識別子 |
| 基盤 | `nexyra-memory` | アロケータ・メモリプール |
| 基盤 | `nexyra-compute` | バックエンド抽象 |
| 基盤 | `nexyra-kernel` | カーネル記述と起動 |
| テンソル・微分 | `nexyra-tensor` | テンソルと基本演算 |
| テンソル・微分 | `nexyra-autograd` | 自動微分 |
| テンソル・微分 | `nexyra-graph` | 動的計算グラフ |
| テンソル・微分 | `nexyra-tokenizer` | 独自 BPE |
| モデル | `nexyra-neural` | ニューラルモジュール |
| モデル | `nexyra-optimizer` | SGD・AdamW |
| モデル | `nexyra-router` | Neural Router・MoE |
| モデル | `nexyra-lm` | 言語モデル本体 |
| 実行 | `nexyra-infer` | 推論エンジン |
| 実行 | `nexyra-train` | 学習ループ |
| インターフェース | `nexyra-api` | OpenAI 互換 API |
| インターフェース | `nexyra-cli` | CLI |
| 分散基盤 | `nexyra-runtime` | 分散ランタイム |
| 分散基盤 | `nexyra-scheduler` | モジュール配置 |
| 分散基盤 | `nexyra-mesh` | ノード管理 |
| 分散基盤 | `nexyra-protocol` | Nexyra Protocol |
| 分散基盤 | `nexyra-collective` | 集合通信 |
| 分散基盤 | `nexyra-storage` | ストレージ抽象 |
| 分散基盤 | `nexyra-checkpoint` | チェックポイント |
| Backend | `nexyra-backend-cpu` | CPU（スカラー / SIMD） |
| Backend | `nexyra-backend-vulkan` | Vulkan Compute |
| Backend | `nexyra-backend-cuda` | CUDA Driver API |
| Backend | `nexyra-backend-levelzero` | Level Zero |
| Backend | `nexyra-backend-hip` | HIP |

## リポジトリ構成

```text
nexyra/
├── Cargo.toml          ワークスペース定義
├── crates/             28 クレート（上表）
├── docs/               設計ドキュメント
├── kernels/            SPIR-V / CUDA C などのカーネルソース
├── models/             モデル定義・設定
├── examples/           実行可能なサンプル
├── benchmarks/         性能測定
├── scripts/            開発用スクリプト
└── tests/              ワークスペース横断の統合テスト
```

## クイックスタート

```bash
# GPU の検出: Vulkan / Level Zero / HIP のデバイス名と VRAM を TSV で表示
cargo run --release -p nexyra-cli -- gpus

# 学習: BPE・LM・重みを model/ に保存（cosine + 勾配クリップ）
cargo run --release -p nexyra-cli -- train \
  --corpus corpus.txt --out model --steps 200 \
  --schedule cosine --warmup 20 --min-lr 0.001 --max-grad-norm 1.0 \
  --val-corpus val.txt --val-every 50 --save-best

# 途中から再開する場合は --resume を付ける
cargo run --release -p nexyra-cli -- train \
  --corpus corpus.txt --out model --steps 100 --resume

# 生成: 保存したモデルからテキストを生成
cargo run --release -p nexyra-cli -- generate \
  --model model --prompt "nexyra " --max-new 32

# API: OpenAI 互換サーバーとして配信
cargo run --release -p nexyra-cli -- serve \
  --model model --addr 127.0.0.1:8080
curl -s http://127.0.0.1:8080/v1/completions \
  -H 'content-type: application/json' \
  -d '{"prompt":"nexyra ","max_tokens":16}'

# ストリーミング（SSE）
curl -N http://127.0.0.1:8080/v1/completions \
  -H 'content-type: application/json' \
  -d '{"prompt":"nexyra ","max_tokens":16,"stream":true}'
```

`nexyra --help` で全オプションを表示します。学習と生成の一連の流れだけを
試すなら `cargo run -p nexyra-cli --example tiny_lm` も使えます。

## ビルドとテスト

Rust stable（1.75 以上）を想定しています。外部 crate を使わないため、
初回ビルドでもレジストリへのアクセスは発生しません。

```bash
cargo build --workspace
cargo test --workspace
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
./scripts/check-no-external-deps.sh
./scripts/check-crate-layout.sh
```

まとめて実行する場合は `./scripts/ci.sh` を使います。
GitHub Actions は kigawa-net org のリポジトリで無効化されているため、
マージ前の検査はこのスクリプトで手元（または自前のランナー）で行います。
`.github/workflows/ci.yml` は有効化された場合に備えて残しています。

GPU バックエンドは対象ドライバと SDK がある環境でのみ有効化する予定です（Phase 4）。
Vulkan のテストはデバイスが無い環境では自動的にスキップされます。

## 依存ポリシー

- 外部 crate への依存は原則禁止（`Cargo.lock` に `source =` が現れたら CI で失敗）
- 機械学習フレームワーク、通信ライブラリ、GPU 演算ライブラリは使用しない
- 使用してよいのは Rust 標準ライブラリと、OS・GPU ドライバが提供する API のみ
- 暗号は独自設計せず、標準仕様と検証済みの OS 機能を利用する

詳細と例外の扱いは [docs/decisions/0001-no-external-deps.md](docs/decisions/0001-no-external-deps.md)。

## ロードマップ

| Phase | 内容 | 状態 |
| --- | --- | --- |
| 0 | 骨格・設計・CI | 完了 |
| 1 | Core / Tensor（CPU 演算・メモリ・dtype） | 完了 |
| 2 | Autograd（逆伝播・Optimizer・数値検証） | 完了 |
| 3 | Language Model（Tokenizer・Transformer・小規模学習） | 完了 |
| 4 | GPU Compute（Vulkan・メモリ・Kernel Fusion） | 完了 |
| 5 | Distributed Runtime（プロトコル・P2P・分散学習） | 完了（実機の障害試験を除く） |
| 6 | Dynamic Neural Graph（Router・動的経路） | 完了（部品。推論・学習への接続は未） |
| 7 | WAN Optimization（圧縮・地理分散・障害復旧） | 進行中 |
| 8 | Large Language Model（大規模学習・Expert・記憶・API） | 進行中（API を前倒し実装） |

各フェーズの成果物と完了条件は [docs/roadmap.md](docs/roadmap.md)。

### 初期プロトタイプ（暫定仕様）

| 項目 | 仕様 |
| --- | --- |
| モデル名 | Nexyra LM v0 |
| パラメータ数 | 100M〜300M |
| Hidden Size | 512 |
| Context Length | 2048 |
| Expert 数 / Routing | 4 / Top-2 |
| ノード数 | 2〜4 |
| Tokenizer / Backbone | 独自 BPE / 独自 Transformer |
| Backend | CPU / Vulkan |
| 学習・通信 | 分散事前学習 / Nexyra Protocol |

デモ配信用の小さなモデルは **Nexyra Kotova**（`nexyra-kotova`）と呼びます。
kigawa-net の公開 README / docs と、赤秘・整形した AI ログ（OpenCode + Claude + Codex、約 55%）で
学習した約 6.27M パラメータの Transformer で、
`deploy/` と `kigawa-net/kigawa-net-k8s` のマニフェストから配信しています。

## 検証項目

| 分類 | 評価指標 |
| --- | --- |
| モデル精度 | Perplexity・Loss・各種ベンチマーク |
| 学習性能 | Tokens/sec・収束速度 |
| 推論性能 | Tokens/sec・TTFT |
| 分散性能 | スケーリング効率 |
| 通信性能 | 転送量・RTT・通信待機時間 |
| メモリ効率 | RAM・VRAM 使用量 |
| 耐障害性 | ノード離脱時の復旧時間 |
| 拡張性 | モジュール追加時の性能変化 |
| 数値精度 | 演算誤差・勾配誤差 |

測定方法は [docs/testing.md](docs/testing.md)。

## ドキュメント

- [docs/architecture.md](docs/architecture.md) — レイヤー構成・データフロー・分散設計
- [docs/crates.md](docs/crates.md) — クレートごとの責務と依存
- [docs/roadmap.md](docs/roadmap.md) — フェーズ別の成果物と完了条件
- [docs/protocol.md](docs/protocol.md) — Nexyra Protocol の通信仕様（案）
- [docs/testing.md](docs/testing.md) — 検証マトリクスと測定方法
- [docs/decisions/](docs/decisions/) — 設計判断の記録（ADR）

## ライセンス

MIT License（[LICENSE](LICENSE)）。
