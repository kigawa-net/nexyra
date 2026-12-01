# アーキテクチャ

Nexyra は「モジュール単位の分散」を最優先に据えた、分散ネイティブなニューラルネットワーク基盤です。
この文書はレイヤー構成・データフロー・分散設計の要点をまとめます。

## 1. レイヤー構成

```text
┌──────────────────────────────────────────────────────┐
│ L7  nexyra-cli             CLI                      │
│ L5  nexyra-api             OpenAI 互換 API          │
├──────────────────────────────────────────────────────┤
│ L4  nexyra-infer           推論                      │
│ L4  nexyra-train           学習                      │
├──────────────────────────────────────────────────────┤
│ L3  nexyra-lm              言語モデル                │
│ L3  nexyra-router          Neural Router             │
│ L3  nexyra-neural          Neural Modules            │
│ L3  nexyra-optimizer       Optimizer                 │
├──────────────────────────────────────────────────────┤
│ L2  nexyra-graph           動的計算グラフ            │
│ L2  nexyra-autograd        自動微分                  │
│ L2  nexyra-tensor          テンソル                  │
│ L2  nexyra-tokenizer       Tokenizer                 │
├──────────────────────────────────────────────────────┤
│ L1  nexyra-memory          メモリ                    │
│ L1  nexyra-compute         バックエンド抽象          │
│ L1  nexyra-kernel          カーネル                  │
├──────────────────────────────────────────────────────┤
│ L0  nexyra-core            共通型・エラー            │
└──────────────────────────────────────────────────────┘
```

分散系のクレート（`mesh` / `protocol` / `collective` / `storage` / `checkpoint` /
`scheduler` / `runtime`）は L6 に置き、上位レイヤから必要に応じて利用します。

依存は常に下位レイヤへの一方向です。逆方向の依存が必要になった場合は、
先にレイヤー設計を見直します。

## 2. クレート依存グラフ

```mermaid
graph TD
    core[nexyra-core]
    memory[nexyra-memory] --> core
    compute[nexyra-compute] --> core
    kernel[nexyra-kernel] --> core
    tensor[nexyra-tensor] --> core
    tensor --> memory
    tensor --> compute
    autograd[nexyra-autograd] --> tensor
    graph[nexyra-graph] --> autograd
    tokenizer[nexyra-tokenizer] --> core
    neural[nexyra-neural] --> graph
    neural --> memory
    optimizer[nexyra-optimizer] --> autograd
    router[nexyra-router] --> neural
    lm[nexyra-lm] --> neural
    lm --> tokenizer
    infer[nexyra-infer] --> router
    infer --> lm
    infer --> tokenizer
    train[nexyra-train] --> neural
    train --> optimizer
    train --> checkpoint
    train --> collective
    api[nexyra-api] --> infer
    api --> lm
    mesh[nexyra-mesh] --> core
    protocol[nexyra-protocol] --> mesh
    collective[nexyra-collective] --> protocol
    collective --> tensor
    storage[nexyra-storage] --> core
    checkpoint[nexyra-checkpoint] --> storage
    checkpoint --> tensor
    scheduler[nexyra-scheduler] --> graph
    runtime[nexyra-runtime] --> scheduler
    runtime --> mesh
    runtime --> protocol
    runtime --> collective
    runtime --> checkpoint
    cli[nexyra-cli] --> api
    cli --> train
    cli --> infer
    cli --> runtime
    cpu[nexyra-backend-cpu] --> compute
    cpu --> kernel
    cpu --> tensor
    vulkan[nexyra-backend-vulkan] --> compute
    vulkan --> kernel
    cuda[nexyra-backend-cuda] --> compute
    cuda --> kernel
    levelzero[nexyra-backend-levelzero] --> compute
    levelzero --> kernel
    levelzero --> cpu
    hip[nexyra-backend-hip] --> compute
    hip --> kernel
```

この依存関係は骨格時点の暫定案です。実装で循環が必要になった場合は、
ADR を追加してから変更します。

## 3. 実行時のデータフロー

### 3.1 推論

```text
text
  -> tokenizer.encode
  -> embedding
  -> backbone（Attention / SSM / FFN）
  -> router（モジュール選択・計算深度の決定）
  -> 選択されたモジュール群（ローカル / リモート）
  -> aggregator（潜在表現の統合）
  -> reasoning controller（必要なら反復）
  -> lm head
  -> sampler
  -> tokenizer.decode
```

`router` は入力の難易度と計算予算から実行回数と経路を決めます。経路は静的なレイヤー列ではなく、
その場で構築される計算グラフです。

### 3.2 学習

```text
batch
  -> forward（推論と同じグラフ）
  -> loss
  -> autograd（逆伝播）
  -> collective（AllReduce など。分散時のみ）
  -> optimizer
  -> checkpoint（定期保存）
```

モジュール単位の学習と全体学習を組み合わせます。モジュールを独立して更新できる一方で、
潜在表現の互換性を保つための正則化・整合性チェックが必要になります（Phase 6 以降の課題）。

## 4. 分散設計

### 4.1 配置の単位

| 粒度 | 対象 | 想定ネットワーク |
| --- | --- | --- |
| Module | Attention / Expert / Memory など | WAN を含む |
| Task | 計算グラフの独立ノード | LAN / WAN |
| Expert | MoE の Expert | LAN / WAN |
| Pipeline | レイヤー区間 | LAN 中心 |
| Data | 学習データのシャード | WAN |
| Tensor | 1 演算の分割 | LAN 中心 |

WAN では通信量の大きい Tensor Parallelism を避け、Module / Task 単位の粗粒度分散を優先します。

### 4.2 ランタイムの責務

- ノードの動的参加・離脱の検出
- 計算資源（CPU・GPU・メモリ・帯域）の自動検出
- モジュールの動的配置とレプリケーション
- ネットワークトポロジーの把握と経路選択
- 計算グラフのスケジューリング
- 障害検出と再スケジューリング
- チェックポイントによる復旧
- 分散キャッシュとノード間の負荷分散

### 4.3 障害時の振る舞い

1. ハートビートの欠落を `nexyra-mesh` が検出する
2. `nexyra-runtime` がそのノード上のモジュールを隔離する
3. レプリカまたは代替ノードへ再配置する
4. 直近のチェックポイントから状態を復元する
5. 復旧時間と失われた計算量をメトリクスとして記録する

## 5. メモリアーキテクチャ

| メモリ | 用途 | 主な置き場所 |
| --- | --- | --- |
| Working Memory | 現在の推論状態 | ノード内 |
| Context Memory | 現在の入力・会話 | ノード内 / KV cache |
| Episodic Memory | 過去の経験 | 分散ストレージ |
| Semantic Memory | 抽象化された知識 | 分散ストレージ |
| Parametric Memory | 学習済みパラメータ | 各ノード |
| Distributed Memory | 複数ノードに分散した記憶 | mesh 全体 |

長期記憶をモデルの重みだけに依存させない構造を目指します。

## 6. 通信

通信は `nexyra-protocol` の独自バイナリプロトコルで行います。TCP を土台にし、
フレーム化・多重化・フロー制御・チャンク転送を自前で実装します。
仕様の詳細は [protocol.md](protocol.md) を参照してください。

通信最適化の方針:

| 技術 | 内容 |
| --- | --- |
| Latent Compression | 潜在表現の圧縮 |
| Activation Quantization | 転送精度の低ビット化 |
| Token Pooling | 転送トークン数の削減 |
| Local Recurrence | ノード内での反復計算 |
| Sparse Routing | 必要なノードのみ利用 |
| KV Cache Locality | KV cache のローカル保持 |
| Async Execution | 非同期並列実行 |
| Topology Awareness | 通信経路を考慮した配置 |

## 7. 決定事項

設計判断は [decisions/](decisions/) に ADR として記録します。

- [0001 外部 crate に依存しない](decisions/0001-no-external-deps.md)
- [0002 分散を前提に置く](decisions/0002-distributed-first.md)
- [0003 ワークスペース構成](decisions/0003-workspace-layout.md)
