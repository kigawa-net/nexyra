# アーキテクチャ

Nexyra は「モジュール単位の分散」を最優先に据えた、分散ネイティブなニューラルネットワーク基盤です。
この文書は Phase 6 完了時点（2026-12-03）の実装を基準に、レイヤー構成・データフロー・
分散設計をまとめます。設計目標と実装済みの機能を混ぜないため、各項目に状態を付けます。

| 記号 | 意味 |
| --- | --- |
| ✅ | 実装済み。テストまたは実機で確認している |
| ◐ | 一部実装。部品はあるが、モデル・CLI・API への接続や一部機能が未完了 |
| ○ | 計画のみ。設計上の位置づけだけを決めている |

## 1. レイヤー構成

依存は「抽象度の層」と「分散基盤」の 2 軸で整理します。分散系のクレートを単一の
L6 に置くと、`router`（モデル層）や `train`（実行層）から見て上位レイヤへの依存に
見えてしまいます。実際の分散基盤は `mesh`（core のみに依存）から `runtime`（graph まで
依存）まで幅があり、利用する層も一様ではありません。そのため分散基盤は層番号を
持たない横断クレート群として扱います（[0004](decisions/0004-distributed-substrate.md)）。

```text
┌──────────────────────────────────────────────────────┐
│ インターフェース  nexyra-cli / nexyra-api            │
├──────────────────────────────────────────────────────┤
│ 実行              nexyra-infer / nexyra-train        │
├──────────────────────────────────────────────────────┤
│ モデル            nexyra-lm / nexyra-router /        │
│                   nexyra-neural / nexyra-optimizer   │
├──────────────────────────────────────────────────────┤
│ テンソル・微分    nexyra-tensor / nexyra-autograd /  │
│                   nexyra-graph / nexyra-tokenizer    │
├──────────────────────────────────────────────────────┤
│ プラットフォーム  nexyra-memory / nexyra-compute /   │
│                   nexyra-kernel                      │
├──────────────────────────────────────────────────────┤
│ 共通              nexyra-core                        │
└──────────────────────────────────────────────────────┘

バックエンド（プラットフォームの下）
  nexyra-backend-cpu / -vulkan / -cuda / -levelzero / -hip

分散基盤（横断。層番号は振らない）
  nexyra-mesh / -protocol / -collective / -storage /
  -checkpoint / -scheduler / -runtime
```

依存は原則として上から下への一方向です。横断クレートは、依存先の深さで位置づけます。

- `mesh` は core のみに依存する最下層。
- `protocol` は `mesh`、`collective` は `tensor` と `protocol`、`checkpoint` は `tensor` と
  `storage`、`scheduler` は `graph` に依存する。
- `runtime` は `scheduler` / `mesh` / `protocol` / `collective` / `checkpoint` をまとめる。

意図的に許容している依存と、設計負債として残っている依存:

| 依存 | 扱い | 理由 |
| --- | --- | --- |
| `nexyra-cli` → 各バックエンド・`storage` | 許容 | CLI は合成ルート（composition root）として全体を組み立てる |
| `nexyra-router` → `nexyra-protocol` | 設計負債 | `TcpTokenLink` が Expert のトークン転送で TCP を使うため。`TokenLink` トレイトと TCP 実装を分離するのが望ましい |
| `nexyra-train` → `collective` / `checkpoint` / `storage` | 許容 | 分散学習とチェックポイントの利用側 |

### 1.1 状態サマリ

| 領域 | 状態 | 内容 |
| --- | --- | --- |
| 単機の学習・推論 | ✅ | Transformer LM、BPE、KV cache、CLI、OpenAI 互換 API |
| GPU 演算 | ◐ | Vulkan の add / matmul / 融合カーネル、Level Zero と HIP の基盤。CUDA は FFI の骨格のみ |
| 分散データ並列 | ✅ | 2〜4 ランクの AllReduce、勾配平均、チェックポイント配布 |
| 分散モジュール並列 | ◐ | 配置計算と Expert のトークン転送。モデル実行への接続は未完了 |
| 動的計算グラフ | ◐ | Router / MoE / 計算深度の部品。推論・学習の既定経路には未接続 |
| 長期記憶 | ○ | 抽象も未実装 |
| WAN 最適化 | ◐ | 遅延計測と再送付きリンク。圧縮・転送時量子化は未実装 |
| 自動障害復旧 | ○ | 手動の再計画・チェックポイント再開まで |

## 2. クレート依存グラフ

`Cargo.toml` の `[dependencies]` と一致させた直接依存です。全クレートが `nexyra-core` に
依存するため、core への辺は省略します。赤いノードは設計負債（1 章）を示します。

```mermaid
graph TD
    memory[nexyra-memory]
    compute[nexyra-compute]
    kernel[nexyra-kernel]
    tensor[nexyra-tensor]
    autograd[nexyra-autograd]
    graph[nexyra-graph]
    tokenizer[nexyra-tokenizer]
    neural[nexyra-neural]
    optimizer[nexyra-optimizer]
    router[nexyra-router]
    lm[nexyra-lm]
    infer[nexyra-infer]
    train[nexyra-train]
    api[nexyra-api]
    cli[nexyra-cli]

    mesh[nexyra-mesh]
    protocol[nexyra-protocol]
    collective[nexyra-collective]
    storage[nexyra-storage]
    checkpoint[nexyra-checkpoint]
    scheduler[nexyra-scheduler]
    runtime[nexyra-runtime]

    bcpu[nexyra-backend-cpu]
    vulkan[nexyra-backend-vulkan]
    cuda[nexyra-backend-cuda]
    levelzero[nexyra-backend-levelzero]
    hip[nexyra-backend-hip]

    tensor --> memory
    tensor --> compute
    autograd --> tensor
    autograd --> compute
    graph --> tensor
    graph --> autograd

    neural --> graph
    neural --> memory
    neural --> tensor
    neural --> compute
    neural --> autograd
    optimizer --> tensor
    optimizer --> autograd
    router --> neural
    router --> graph
    router --> compute
    router --> tensor
    router --> protocol
    lm --> neural
    lm --> tokenizer
    lm --> tensor
    lm --> compute
    lm --> autograd

    infer --> router
    infer --> lm
    infer --> tokenizer
    infer --> graph
    infer --> neural
    infer --> memory
    infer --> tensor
    infer --> compute
    infer --> autograd
    train --> neural
    train --> optimizer
    train --> checkpoint
    train --> collective
    train --> lm
    train --> tokenizer
    train --> graph
    train --> tensor
    train --> autograd
    train --> compute
    train --> storage

    api --> infer
    api --> lm
    api --> tokenizer
    cli --> api
    cli --> train
    cli --> infer
    cli --> runtime
    cli --> bcpu
    cli --> lm
    cli --> storage
    cli --> autograd
    cli --> compute
    cli --> tokenizer

    protocol --> mesh
    collective --> tensor
    collective --> mesh
    collective --> protocol
    checkpoint --> tensor
    checkpoint --> storage
    scheduler --> graph
    runtime --> scheduler
    runtime --> mesh
    runtime --> protocol
    runtime --> collective
    runtime --> checkpoint
    runtime --> graph

    bcpu --> memory
    bcpu --> compute
    bcpu --> kernel
    bcpu --> tensor
    vulkan --> compute
    vulkan --> kernel
    cuda --> compute
    cuda --> kernel
    levelzero --> compute
    levelzero --> kernel
    levelzero --> bcpu
    hip --> compute
    hip --> kernel

    classDef debt fill:#fee,stroke:#c00,stroke-width:2px;
    class router,protocol debt;
```

補足:

- `nexyra-tokenizer`、`nexyra-mesh`、`nexyra-storage` は core 以外に依存しない。
- `nexyra-infer` は `router` に依存しているが、現時点で Router / MoE を推論経路には使っていない
  （3 章）。依存だけが先に存在する状態で、接続時に解消するか依存を外すかを判断する。
- `nexyra-scheduler` は `graph` に依存するが、現在の `plan` / `plan_with_latency` は
  モジュール名・メモリ・GPU・遅延だけを使い、グラフのノードは見ていない。

## 3. 実行時のデータフロー

### 3.1 推論（✅ 現状の既定経路）

```text
text
  -> BpeTokenizer::encode
  -> TransformerLm::forward（プロンプト） / forward_step（KV cache を更新）
  -> logits
  -> Sampler（greedy・temperature・top-k・top-p・repetition penalty）
  -> BpeTokenizer::decode
```

`CachedGenerator` が層ごとの KV cache（`LmCache`）を使い、プロンプト以降を 1 トークンずつ
進めます。`nexyra-api` の `/v1/completions` と `/v1/chat/completions` は、CLI の
`ModelCompleter` 経由でこの経路を呼びます。モデルは 1 つで、生成は `Mutex` により
直列化されます。

### 3.2 動的ニューラル経路（◐ 部品のみ）

```text
text -> tokenizer -> embedding -> backbone
  -> Router（top-k 選択・負荷分散損失）
  -> Moe（dispatch / combine。Expert はローカルまたは TokenLink 経由のリモート）
  -> DepthPolicy（難易度と計算予算から反復回数を決定）
  -> lm head
```

`Router` / `Moe` / `DepthPolicy` / `latent_consistency_loss` / `ExpertPlacement` /
`exchange_tokens` は `nexyra-router` に実装され、単体テストとメモリ・TCP の転送テストが
あります。ただし `TransformerLm`、`nexyra-infer`、CLI、API には接続されていません。
`aggregator`（潜在表現の統合）と `reasoning controller`（反復制御）は未実装です。

### 3.3 学習（✅ 現状の既定経路）

```text
TokenDataset
  -> Trainer::run / run_with_validation
  -> TransformerLm::forward_batch（可変長は forward_batch_varlen）
  -> cross entropy
  -> autograd（逆伝播）
  -> all_reduce_gradients（データ並列時のみ）
  -> SGD / AdamW（warmup・cosine・勾配クリップ）
  -> Checkpoint::save（save_async で非同期保存も可）
```

分散時は `Trainer::run_distributed` / `run_distributed_with_checkpoint` を使います。
rank 0 のチェックポイントを `broadcast_checkpoint_bytes` で全ランクへ配り、各ランクが
`LocalStore` に保存します。共有ストレージは不要です。2〜4 ランクでパラメータ一致を
検証済みです。

### 3.4 モジュール単位の学習（◐ 部品のみ）

`Moe::forward_dispatched` + `aux_loss` + `latent_consistency_loss` を SGD で回す
テストはありますが、`Trainer` の学習ループには統合されていません。

## 4. 分散設計

### 4.1 配置の単位

| 粒度 | 状態 | 実装 |
| --- | --- | --- |
| Module | ◐ | `scheduler::plan` / `plan_with_latency`（メモリ・GPU アフィニティ・遅延を使う決定的貪欲法）と `runtime::Runtime` の再計画。モジュールの実体を起動・移動する仕組みは未接続 |
| Task | ◐ | `runtime::run_parallel`（ローカル固定ワーカー）。ネットワーク越しのタスク分散は未実装 |
| Expert | ◐ | `ExpertPlacement` と `exchange_tokens`（メモリ / TCP）。`Moe` への接続はテストのみ |
| Pipeline | ○ | 未実装 |
| Data | ✅ | `all_reduce_gradients`、`Trainer::run_distributed`、2〜4 ランクで検証 |
| Tensor | ◐ | `tensor::split` / `concat`、`all_to_all_mesh`。モデルへの適用は未実装 |

WAN では通信量の大きい Tensor Parallelism を避け、Module / Task 単位の粗粒度分散を
優先する方針です。現状はこの方針に沿って、データ並列とモジュール配置の部品が先に
実装されています。

### 4.2 ランタイムの責務

| 責務 | 状態 | 実装 |
| --- | --- | --- |
| ノードの参加・離脱・ハートビート | ✅ | `mesh::Membership`。時刻は呼び出し側がミリ秒で渡す |
| 計算資源の検出 | ◐ | `Capabilities`（CPU コア数・メモリ・GPU 名）は手動設定。自動検出は未実装 |
| モジュール配置とレプリケーション | ✅ | `scheduler::plan`。置けない場合は部分配置を返さずエラー |
| トポロジ把握と経路選択 | ◐ | `Topology` と `LatencyTable`。経路選択は未実装 |
| 計算グラフのスケジューリング | ○ | モジュール配置のみ。グラフのノードをノードへ割り当てる仕組みは未実装 |
| 障害検出と再スケジューリング | ◐ | `Membership::prune` + `Runtime::handle_expired`。タイマーとネットワーク監視は呼び出し側 |
| チェックポイントによる復旧 | ✅ | `Checkpoint` と `Trainer::load`。自動復旧は未実装 |
| 分散キャッシュと負荷分散 | ○ | 未実装 |

### 4.3 障害時の振る舞い

現状の実装でできること:

1. `Membership::prune(now_ms)` が期限切れのノードを検出して返す。
2. `Runtime::handle_expired` が生存ノードだけで配置を計算し直す。
3. 再配置に失敗した場合は、以前の配置を保持してエラーを返す。
4. `Trainer::load` または `run_distributed_with_checkpoint` でチェックポイントから再開する
   （ランクの再起動は手動）。

未実装:

- 障害ノード上のモジュールの隔離と、レプリカへの自動切り替え
- 実行中グラフの再スケジューリングと再実行
- 復旧時間・失われた計算量の自動計測

## 5. メモリアーキテクチャ

| メモリ | 状態 | 実装 |
| --- | --- | --- |
| Working Memory | ✅ | `nexyra-graph` のノードアリーナが保持する中間テンソル |
| Context Memory | ✅ | `LmCache`（層ごとの `HeadCache` による KV cache）。プロセス内のみ |
| Parametric Memory | ✅ | `TransformerLm` の重み（Graph の葉）と `Checkpoint` |
| Distributed Memory | ◐ | `tensor::split` / `concat` と `all_to_all_mesh`。学習・推論への適用は未実装 |
| Episodic Memory | ○ | 未実装 |
| Semantic Memory | ○ | 未実装 |

長期記憶をモデルの重みだけに依存させない方針は維持しますが、Episodic / Semantic は
まだ抽象もありません。まずは KV cache とチェックポイントで扱える範囲を明確にし、
その上で分散ストレージ（`nexyra-storage`）に載せる設計を詰めます。

## 6. 通信

### 6.1 実装済み

- フレーム: 16 バイトヘッダ（magic `NXYR`、version 1、type、flags、stream、length）。
  1 フレームのペイロード上限は 16 MiB。
- TCP トランスポート: `Connection`、増分デコーダ `FrameDecoder`、ストリーム多重化
  `MuxConnection`。
- テンソル転送: `TensorMeta` + `TensorChunk`、最終チャンクフラグ、ACK 付きウィンドウ、
  タイムアウト再送。
- 輻輳制御: `CongestionWindow`（AIMD）。`ReliableFrameLink` が ACK・再送・AIMD を
  バックグラウンドの送受信スレッドで処理する。
- 暗号: ChaCha20-Poly1305、X25519 ハンドシェイク、Ed25519 署名、SHA-256 による
  セッション鍵派生。
- メッセージ: Hello、NodeInfo、Heartbeat の符号化。

`FLAG_COMPRESSED` と `FLAG_QUANTIZED` はフレーム上で定義済みですが、圧縮・転送時量子化は
まだ実装していません。

### 6.2 通信最適化の状態

| 技術 | 状態 | 実装 |
| --- | --- | --- |
| Reliable WAN Link | ✅ | `ReliableFrameLink`（ACK・再送・AIMD） |
| KV Cache Locality | ✅ | KV cache を生成側ノードに保持 |
| Sparse Routing | ◐ | Router の top-k 選択。通信経路は考慮しない |
| Async Execution | ◐ | `Trainer::save_async` と `run_parallel`。計算と通信のオーバーラップは未実装 |
| Topology Awareness | ◐ | `plan_with_latency`。経路選択は未実装 |
| Latent Compression | ○ | 未実装 |
| Activation Quantization | ○ | INT8 演算はあるが、転送時の量子化は未実装 |
| Token Pooling | ○ | 未実装 |
| Local Recurrence | ○ | 未実装 |

### 6.3 未確定事項

UDP、NAT 越え、ノード探索（DHT / Gossip）、圧縮方式、後方互換のポリシーは
[protocol.md](protocol.md) の「未確定事項」で管理します。

## 7. 設計上の負債と次の判断

1. **`nexyra-router` → `nexyra-protocol`**: `TcpTokenLink` をモデル層から追い出す。
   `TokenLink` トレイトは `nexyra-router` に残し、TCP 実装を `nexyra-collective` か
   新しい転送クレートへ移す。
2. **分散基盤の層番号**: 単一レイヤーにせず横断クレートとして扱う（[0004](decisions/0004-distributed-substrate.md)）。
3. **Phase 6 の部品が未接続**: Router / MoE / DepthPolicy を `nexyra-infer` と
   `Trainer` に接続するか、依存だけ残して保留するかを決める。
4. **Aggregator / Reasoning Controller**: 動的経路の設計には必要だが、まだ抽象がない。
5. **圧縮フラグが未使用**: フレームだけ先に定義されている。実装するか、フラグを
   予約として明記する。
6. **自動障害復旧**: 現状は手動の再計画と再起動。タイマー・監視・自動再開を
   `nexyra-runtime` に寄せるか、上位の運用層に置くかを決める。
7. **API の並行性**: モデルを `Mutex` で直列化している。バッチ推論や複数モデルを
   扱うには、生成器の分離とスケジューリングが必要。
8. **クレート冒頭コメントの追随**: `nexyra-infer` の「投機的デコード」、
   `nexyra-scheduler` の「遅延は未考慮」、`nexyra-api` のエンドポイント一覧など、
   実装より先行・不足した記述が残っている。`docs/crates.md` はこの見直しで更新済み。

## 8. 決定事項

設計判断は [decisions/](decisions/) に ADR として記録します。

- [0001 外部 crate に依存しない](decisions/0001-no-external-deps.md)
- [0002 分散を前提に置く](decisions/0002-distributed-first.md)
- [0003 ワークスペース構成](decisions/0003-workspace-layout.md)
- [0004 分散基盤を横断レイヤーとして扱う](decisions/0004-distributed-substrate.md)
