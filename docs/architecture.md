# アーキテクチャ

Nexyra は「モジュール単位の分散」を最優先に据えた、分散ネイティブなニューラルネットワーク基盤です。
この文書は Phase 6 完了時点（2026-12-03）の実装を基準に、レイヤー構成・データフロー・
分散設計をまとめます。設計目標と実装済みの機能を混ぜないため、各項目に状態を付けます。

| 記号 | 意味 |
| --- | --- |
| ✅ | 実装済み。テストまたは実機で確認している |
| ◐ | 一部実装。部品はあるが、モデル・CLI・API への接続や一部機能が未完了 |
| ○ | 計画のみ。設計上の位置づけだけを決めている |

## 設計優先度: 分散とスループット

Nexyra の主目的は、複数ノードの計算資源を束ねて 1 つのモデルの**集約スループット**を
上げることです。単一リクエストの遅延（TTFT）は制約として扱い、最適化の目的にはしません。
この優先度は [0005](decisions/0005-throughput-first.md) に記録しています。

| 優先度 | 方針 | 帰結 |
| --- | --- | --- |
| 1 | 集約スループット > 単一リクエスト遅延 | バッチング・パイプライン・レプリカを優先し、TTFT は上限だけ決める |
| 2 | 計算資源を遊ばせない | 推論は continuous batching、学習はマイクロバッチでアクセラレータを埋める |
| 3 | 通信を計算で隠す | AllReduce を逆伝播と重ね、チェックポイントは非同期に保存する |
| 4 | 通信量を減らす | 転送時の量子化・圧縮を精度予算つきで使う |
| 5 | スループットは複製、容量は分割 | レプリカで並列度を上げ、メモリに収まらないモデルだけ分割する |
| 6 | WAN は粗粒度、LAN は細粒度 | WAN で Tensor Parallel を避け、Module / Pipeline を優先する |

スループットは次のモデルで捉えます。

```text
tokens/sec ≈ 1 ステップのトークン数 / (計算時間 + 露出した通信時間)
```

`露出した通信時間` を 0 に近づけるのが分散設計の仕事です。バッチを大きくしても計算時間が
増えすぎる場合や、KV cache がメモリに収まらない場合は、レプリカや Pipeline で分割します。

現状のボトルネックは、上から順に「API のバックプレッシャとスケジューラ → 重み読み出しの
帯域（f32 は帯域律速の疑い、量子化は CPU で AVX2 化済み）→ GPU バックエンド未接続 →
通信のオーバーラップなし → WAN 帯域」です。
個別の設計は 7 章にまとめます。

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
| GPU 演算 | ◐ | Vulkan の add / matmul / 融合カーネル、Level Zero と HIP の基盤。CUDA は FFI の骨格のみ。小さい GPU のデバイス配置と実行中の増減は `scheduler` / `runtime` まで実装 |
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
`ModelCompleter` 経由で、モデルを所有する単一の生成ワーカーへリクエストを積みます。
`f32` 推論では `BatchRunner`（`forward_step_batch`・`LmBatchCache`・`KvCachePool`・
`PrefixCache`）が複数系列をまとめて 1 トークンずつ進め、量子化推論はワーカー内で
1 系列ずつ実行します。優先度と分割 prefill を持つスケジューラ、デコード込みの
トークン予算（`max_batch_tokens`）、待ち時間上限（`deadline_steps`）は実装済みです。
prefix は非破壊に共有でき（`KvColumn`、ADR 0010）、同じプロンプトで同時に走る
リクエストが再 prefill を避けられます。観測は `GET /metrics`（Prometheus テキスト）で行えます。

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
| Device | ◐ | `scheduler::plan_devices`（GPU に収まれば GPU、収まらなければ CPU）と `runtime` のデバイス台帳・増減。実行層の drain は未実装 |

WAN では通信量の大きい Tensor Parallelism を避け、Module / Task 単位の粗粒度分散を
優先する方針です。現状はこの方針に沿って、データ並列とモジュール配置の部品が先に
実装されています。

### 4.2 ランタイムの責務

| 責務 | 状態 | 実装 |
| --- | --- | --- |
| ノードの参加・離脱・ハートビート | ✅ | `mesh::Membership`。時刻は呼び出し側がミリ秒で渡す |
| 計算資源の検出 | ◐ | `Capabilities`（CPU コア数・メモリ・GPU 名・GPU 一覧）は手動設定。GPU 一覧は `protocol` v2 で伝達し、`runtime::node_join` が台帳に載せる。VRAM は Vulkan の `detect_devices`、Level Zero / HIP の `memory_info` で自動検出でき、`nexyra gpus` で一覧できる |
| モジュール配置とレプリケーション | ✅ | `scheduler::plan`。置けない場合は部分配置を返さずエラー |
| GPU の増減 | ◐ | `runtime::attach_gpu` / `detach_gpu` / `replan_devices` が台帳を更新し、`DeviceChange` の差分を返す。`apply_device_update` が prepare → drain → stop → start の順を固定。実際の `DeviceExecutor` は未接続 |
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

- フレーム: 16 バイトヘッダ（magic `NXYR`、version 2、type、flags、stream、length）。
  1 フレームのペイロード上限は 16 MiB。v1 とは非互換。
- TCP トランスポート: `Connection`、増分デコーダ `FrameDecoder`、ストリーム多重化
  `MuxConnection`。
- テンソル転送: `TensorMeta` + `TensorChunk`、最終チャンクフラグ、ACK 付きウィンドウ、
  タイムアウト再送。
- 輻輳制御: `CongestionWindow`（AIMD）。`ReliableFrameLink` が ACK・再送・AIMD を
  バックグラウンドの送受信スレッドで処理する。
- 暗号: ChaCha20-Poly1305、X25519 ハンドシェイク、Ed25519 署名、SHA-256 による
  セッション鍵派生。
- メッセージ: Hello、NodeInfo（GPU 一覧を含む）、Heartbeat の符号化。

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

## 7. 分散とスループットの設計

### 7.1 ボトルネックの順序

現状の実装をスループット順に見たボトルネックです。上から直すほど効果が大きいと
見積もっています。

| 順 | ボトルネック | 現状 | 対策 |
| --- | --- | --- | --- |
| 1 | API のバックプレッシャとスケジューラ | 生成ワーカー＋上限付きキュー（64 件）、購読解除時の `cancel`、優先度とエージング、`max_prefill_tokens` による分割 prefill、`deadline_steps` による待ち切れ、`max_batch_tokens` によるデコード込みのトークン予算、`DELETE /v1/requests/{id}` による明示的なキャンセルは実装済み（`f32` は `BatchRunner` でバッチ、量子化は直列）。AVX2 matmul の 4×16 タイル化、グラフ行演算の借用化（`to_vec()` 除去）、Attention スコア計算の並列化（rayon、batch ≥ 2 のみ）も実装済み | 射影・出力投影のグラフ演算は直列だが、融合しても 1 ステップの 2〜8%（`step_breakdown`）。重み読み出しと量子化経路を優先する |
| 2 | 推論バッチ未対応 | `forward_step_batch`・バッチ KV cache・`CachedBatchGenerator`・`BatchRunner`（簡易 continuous batching）・`KvCachePool`（系列単位の再利用）・`PrefixCache`（prefix の非破壊な共有。K/V は `KvColumn`、列単位の Arc COW、ADR 0010）は実装済み。ブロック単位のページングは読み出しが 1.36〜1.65 倍遅くなるため採用しない | KV cache がメモリに収まらない場合のオフロード |
| 3 | GPU 未接続 | Vulkan は `Backend` 接続済みで、CLI / API の f32 生成・配信から選択可能。add / matmul は GPU。norm / softmax は GPU カーネルがあるが、ホスト転送込みでは CPU より遅いため CPU フォールバック | デバイス常駐テンソルとカーネル融合で転送をなくし、norm / softmax も GPU で使う |
| 4 | 通信のオーバーラップなし | AllReduce はステップ末尾で同期待ち | 勾配バケットと非同期集合通信 |
| 5 | 転送量 | 圧縮・量子化フラグは定義のみ | 活性化量子化・潜在圧縮 |
| 6 | 配置が静的同期的 | メモリ・GPU 名・遅延のみ。VRAM を見ない | 帯域・負荷・VRAM・レプリカ数を入力に追加 |

### 7.2 推論スループット（◐ 一部）

目標とする構成:

```text
client
  -> API（受付・認証・バックプレッシャ）
  -> request queue
  -> continuous batch scheduler（系列の追加・完了をステップ境界で反映）
       -> KV cache pool（系列ごとのブロック確保・解放、prefix 共有）
  -> model executor（バッチ化した forward_step）
       -> local backend（CPU / GPU）
       -> remote stage（Pipeline / Expert。必要な場合のみ）
  -> per-request stream（SSE）
```

必要な部品:

- `forward_step_batch`: 系列ごとの KV cache を持ち、可変長バッチを 1 ステップ進める（実装済み）。
- `BatchRunner`: 待ち行列からステップ境界で `max_batch` まで受け付け、完了系列を
  cache から除去して空き枠に次のリクエストを入れる簡易 continuous batching（実装済み）。
  `cancel` で待機中・実行中の系列を取り消し、cache をプールへ戻せる（実装済み）。
- `BatchScheduler`: 待ち行列の上限（64 件）によるバックプレッシャ、優先度
  （0..=255）と待ちステップによるエージング（同値は FIFO）、`max_prefill_tokens`
  による prefill の分割、`deadline_steps` による待ち切れ（`BatchEvent::Expired`）、
  `max_batch_tokens` によるデコード込みのトークン予算は実装済み。API の生成ワーカーは
  256 ステップで期限切れにし、バッチトークンは 4096 に制限する。
- `KvCachePool`: 完了系列の層キャッシュを系列単位で空にして再利用する（実装済み）。
- `PrefixCache`: 完了したプロンプトの KV cache をトークン列で保持し、次の
  リクエストとの最長共通接頭辞（LCP）までを再利用して残りだけを prefill する
  （実装済み）。プロンプト全体が一致しなくても共通部分を使える。
  `clone_longest` はエントリを消さず cache を返すので、同じ prefix を持つ
  同時リクエストが何本あっても prefill は 1 回で足りる。cache の K/V は
  `KvColumn`（連続 `Vec` を `Arc` で包んだ列単位 COW）で、共有中の最初の
  1 回だけ列全体を複製する（ADR 0010）。
- API の非同期化: `Completer` をキュー経由にし、生成ワーカーと HTTP スレッドを分離する（実装済み）。
  購読をやめた系列（切断・sink エラー）は次のステップで取り消す。
- 計測: `GET /metrics` で Prometheus テキストを公開（実装済み）。リクエスト数、
  応答結果、生成トークン数、プロンプトトークン数、ステップ数、TTFT のヒストグラム
  （`histogram_quantile` で p50/p95 を算出可能）、バッチの active/prefilling/pending、
  KV/prefix キャッシュのヒット数、ステップ時間とデコード時間の合計、
  デコード時間あたりの tokens/sec（`nexyra_serve_tokens_per_second`）を含む。

現状は `forward_step_batch`・`CachedBatchGenerator`・`BatchRunner`（キャンセル付き）・
`KvCachePool`（系列単位の再利用）・`PrefixCache`（プロンプト prefix の再利用）・
API の生成ワーカー（上限付きキュー、優先度とエージング、分割 prefill）・
`/metrics`（Prometheus）まで実装済み。`f32` 推論は複数リクエストをバッチし、
量子化推論はワーカー内で直列に処理する。CPU の AVX2 matmul を 4 行 × 16 列の
タイルにしてから行列積は 3 倍前後になり（`benchmarks/models/matmul_kernel.md`）、
バッチ推論でも small は batch 8 が batch 1 の 2.2 倍、medium は 2.1 倍まで来た。
グラフの行演算（埋め込みの行引き・正規化・softmax・SiLU）が連続テンソルを
毎回複製していたのを借用に変え、medium のデコード 1 ステップが 1.14〜1.20 倍
になった（`benchmarks/models/ops_borrow.md`）。
Attention の系列ループを連結行列積に置き換える試みは、他系列の列まで計算して
しまうため効果がなく、採用していない。代わりにスコア計算を rayon で
ヘッド × 系列ごとに並列化し、batch 8 のデコードが small 1.65 倍・medium 1.33 倍
になった（`benchmarks/models/attention_parallel.md`）。batch 1 は並列化せず、
並列の手間が費用を上回るため。1 ステップの内訳は `step_breakdown` で測り、
Attention 全体がモデル 1 ステップの 3〜14%、そのうち射影と出力投影は半分程度
（全体の 2〜8%）と見積もった。中身は層あたりの費用が層数に対して超線形に増え、
重み読み出し（medium で 1 ステップ約 22 MB）が帯域律速に近い。prefix の共有は `KvColumn`（列単位の Arc COW）で
実装し、デコード性能は同等のまま同じ prefix の同時リクエストが再 prefill を
避けられるようになった（`benchmarks/models/kv_column.md`）。ブロック単位の
ページングは読み出しが 1.36〜1.65 倍遅くなるため採用しない（ADR 0010）。
量子化の CPU 経路はスカラーの参照実装を経由していたのを AVX2 に変え、
i8 で 1.6〜2.9 倍、i4 で 3.6〜6.9 倍になった
（`benchmarks/models/quant_cpu.md`、ADR 0011）。

### 7.3 学習スループット（◐ 一部）

- **データ並列**: 勾配をバケットに分け、逆伝播の完了した層から AllReduce を開始して
  計算と重ねる。現状はステップ末尾に同期的に平均している。
- **勾配圧縮**: FP16 / INT8 で転送量を減らす。精度への影響を検証してから既定にする。
- **Pipeline 並列**: マイクロバッチを流し、1F1B で計算と転送を重ねる。WAN 向けの本命。
- **Expert 並列**: `exchange_tokens` の dispatch / combine を計算と重ね、capacity factor で
  負荷を平準化する。
- **チェックポイント**: `save_async` は実装済み。次は保存中の学習継続時間を計測する。

### 7.4 通信と配置

- 集合通信は非同期 API を用意し、呼び出し側が計算と重ねられるようにする。
- `ReliableFrameLink` の送受信スレッドを複数ストリームで使い、チャンク転送をパイプライン化する。
- `FLAG_COMPRESSED` / `FLAG_QUANTIZED` を実装し、精度予算（例: 検証 loss の悪化許容）を
  ADR で決める。
- `scheduler` の入力に帯域・現在負荷・レプリカ数を追加する。遅延だけでなく
  「転送量あたりのスループット」で配置を決める。
- レプリカはスループット、分割は容量のための手段として使い分ける。

### 7.5 実装順（スループット優先）

| 順 | 作業 | 効果 | 主な変更先 |
| --- | --- | --- | --- |
| 1 | API の直列化解除と continuous batching | 最大 | `nexyra-infer`, `nexyra-api`, `nexyra-cli`（生成ワーカー・`BatchRunner`・優先度付きスケジューラ・分割 prefill は実装済み） |
| 2 | `forward_step_batch` と KV cache プール | 大 | `nexyra-lm`, `nexyra-infer`（`forward_step_batch`・`CachedBatchGenerator`・`BatchRunner`・`KvCachePool`・`PrefixCache` は実装済み。prefix の非破壊な共有（`KvColumn`）まで実装、ブロックページングは不採用（ADR 0010）） |
| 3 | Vulkan を `Backend` に接続し、CLI / API から選択可能にする | 大 | `nexyra-backend-vulkan`, `nexyra-cli` |
| 4 | VRAM 検出とデバイス情報の `mesh` / `protocol` 接続（Vulkan / Level Zero / HIP 実装済み） | 大 | `nexyra-mesh`, `nexyra-protocol`, `nexyra-scheduler`, `nexyra-runtime` |
| 5 | 勾配バケットと AllReduce のオーバーラップ | 大 | `nexyra-train`, `nexyra-collective` |
| 6 | 帯域・負荷を考慮した配置とレプリカ | 中 | `nexyra-scheduler`, `nexyra-runtime` |
| 7 | Pipeline 並列（WAN 向け） | 中 | `nexyra-train`, `nexyra-infer`, `nexyra-protocol` |
| 8 | 転送時圧縮・量子化 | 中 | `nexyra-protocol`, `nexyra-tensor` |
| 9 | 自動復旧・エラスティック増減 | 小（初期） | `nexyra-runtime` |

### 7.6 初期目標

ハードウェアとモデル規模に依存するため、`benchmarks/` の実測で更新する暫定値です。

| 指標 | 初期目標 |
| --- | --- |
| 単機推論 | batch 8 の tokens/sec が batch 1 の 3 倍以上 |
| 分散学習 | 4 ランクでスケーリング効率 70% 以上 |
| 通信待機 | 学習ステップ時間に占める露出通信時間 20% 未満 |
| TTFT | 対話用途で p95 1 秒以内（モデル規模別に再設定） |

数値は達成すべき契約ではなく、設計判断を比較するための基準として扱います。

## 8. 小さい GPU の扱い

大きな GPU を 1 枚持つ構成を前提にしません。4〜8 GB の GPU、integrated GPU、CPU だけの
ノードが混在しても、モデルを分割して動かせることを目標にします。方針は
[0006](decisions/0006-small-gpu.md) に記録しています。

### 8.1 前提とするデバイス

| デバイス | 想定 | 扱い |
| --- | --- | --- |
| 小さい discrete GPU | 4〜8 GB VRAM | 収まるモジュールだけ担当。収まらない分は CPU / 他ノードへ |
| Integrated GPU | 共有メモリ | Vulkan 経由。VRAM 予算は控えめに見積もる |
| CPU only | 大容量 RAM | フォールバック先。推論・学習の一部を担当 |
| 大きい GPU | 24 GB 以上 | 大きいモジュールやレプリカを優先配置 |

### 8.2 メモリ予算と配置

現状の `Capabilities` は CPU コア数・ホストメモリ・GPU 名だけで、VRAM を持っていません。
`NodeCapacity` もノード単位のメモリだけを見るため、同じノードの GPU と CPU を区別できません。
次のように拡張します。

- `Capabilities` に GPU の VRAM と種類（discrete / integrated）を追加する。
- `scheduler` にデバイス単位の配置（`DeviceCapacity` / `DevicePlacement` / `plan_devices`）を追加する。
- 1 ノードに複数の GPU を許可し、GPU は安定した ID で識別する。
- モジュールが GPU に収まれば GPU、収まらなければ同じノードの CPU、それも無理なら他ノードへ置く。
- GPU は「収まる中で最も小さい空き」を選び、大きい GPU を温存する。
- 量子化・分割を先に検討し、それでも収まらない場合だけエラーにする。

`plan_devices` は実装済みで、4 GB の GPU に 3 GB のモジュールを置き、残り 2 GB の
モジュールを CPU へ逃がす組合せと、1 ノード 2 枚の GPU を使い分ける組合せを
テストしています。`runtime` のデバイス台帳と実行中の増減も実装済みです。
GPU 一覧は `Capabilities` から `protocol` v2 で伝達し、`node_join` が自動で台帳に載せます。
VRAM は Vulkan の `detect_devices` / `VulkanBackend::vram_bytes`、Level Zero の
`memory_info`（`LevelZeroBackend::vram_bytes`）、HIP の `memory_info` /
`total_memory_bytes` で検出できます。

### 8.3 推論

- 重みは INT8 / INT4、活性は必要に応じて INT8 に量子化する。CPU は INT8 / INT4 を実装済み。
  GPU は Vulkan の INT8 / INT4 行列積（i32 累積、16×16 共有メモリタイル）を実装し、
  `QuantizedMatmul` 経由で量子化線形層の `forward_with` から使える。CLI では
  `nexyra generate --quantized i8|i4 --backend cpu|vulkan` と
  `nexyra serve --quantized i8|i4 --backend cpu|vulkan` で選ぶ。量子化生成は
  `QuantizedCache` と `forward_step_with` による増分推論（K/V は `f32` で保持）。
  CPU の経路は AVX2 の `dot` と SSE2 のニブル展開を使う（`CpuQuantizedMatmul` の
  スカラー実装は正しさの比較基準、ADR 0011）。
  `f32` の生成・配信も `--backend vulkan` を選べる（add / matmul は GPU、
  norm や softmax は CPU フォールバック）。Vulkan には softmax / RMSNorm の
  カーネルもあるが、ホスト⇔デバイスの転送が毎回入るため小さな行列では CPU より
  遅く、`Backend` の既定経路では使わない（明示 API のみ）。
- KV cache は系列ごとに予算を持ち、上限を超えたら batch を縮小するか cache を退避する。
- モデルが 1 デバイスに収まらない場合は、層またはモジュール単位で分割し、
  Pipeline / Module 並列で動かす。
- batch size は空き VRAM から決める。固定値にしない。
- OOM は回復可能な状態として扱い、batch と cache を下げて再試行する。

### 8.4 学習

- 小さい GPU では勾配蓄積で実効バッチを稼ぎ、活性チェックポイントでメモリを抑える。
- AdamW の optimizer 状態はパラメータの 2 倍のメモリを使うため、必要なら CPU へオフロードする。
- 収まらないモデルは Pipeline 並列で分割する。WAN では Module 並列を優先する。
- 小さい GPU はデータ並列の参加者として、自分のバッチだけを処理する。
- デバイス間で速度差があるため、最も遅いノードに合わせず、マイクロバッチで負荷をならす。

### 8.5 バックエンドとフォールバック

- Vulkan を移植性の基準にする。integrated / discrete を問わず動かせる。
- Level Zero / HIP / CUDA は追加の高速化として扱い、必須にしない。
- 各バックエンドは VRAM 予算を公開する。Vulkan は `VulkanBackend::vram_bytes` と
  `detect_devices`、Level Zero は `LevelZeroBackend::vram_bytes`、HIP は
  `Hip::memory_info` / `total_memory_bytes` で返す（実装済み）。
- デバイス初期化に失敗したら CPU へフォールバックし、起動自体は失敗させない。
- OOM 時は「batch 縮小 → KV cache 縮小 → CPU オフロード → 別ノード」の順で試す。

### 8.6 実行中の GPU 増減

GPU は起動時に固定せず、実行中に増減できるものとして扱います。方針は
[0007](decisions/0007-hot-gpu.md) に記録しています。

- `runtime` がノードごとのデバイス台帳（GPU の ID・名前・VRAM、CPU メモリ）を持つ。
- GPU の増減は `attach_gpu` / `detach_gpu` で台帳に反映し、その場で `plan_devices` を
  やり直す。新しい配置が成立しない操作は、台帳も配置も変えずにエラーにする。
- 再配置の結果は `DeviceUpdate` として、旧配置との差分（`DeviceChange::Added` /
  `Removed`）を返す。実行層は追加分を起動し、削除分を drain してから止める。
- 減設は「drain → `detach_gpu` → 再配置」の順。`detach_gpu` が成功してから物理的に外す。
- 増設は「`attach_gpu` → 再配置 → 起動」の順。既存のレプリカは維持し、差分だけ動かす。
- GPU の ID は増減しても変わらない。1 枚外しただけで後続の GPU の配置が
  「移動」に見えることはない。
- ノードの離脱・期限切れはデバイス台帳からも外し、`handle_device_leave` /
  `handle_device_expired` で再配置する。

```text
attach_gpu(node, gpu)
  -> 台帳に追加
  -> plan_devices
  -> 成功: 台帳と配置を更新、DeviceChange を返す
  -> 失敗: 何も変えずエラー

detach_gpu(node, gpu_id)
  -> 対象を除いた台帳で plan_devices
  -> 成功: 台帳と配置を更新、DeviceChange を返す（呼び出し側が drain 済みであること）
  -> 失敗: 何も変えずエラー（代替容量を先に用意する）
```

差分の適用順は `runtime::apply_device_update` が固定します。

```text
1. 追加分の prepare（重みの読み込み・ウォームアップ）
2. 削除分の drain（新規リクエストを止め、処理中を完了）
3. 削除分の stop
4. 追加分の start
```

prepare が失敗した場合は何も停止しません。実行層は `DeviceExecutor` を実装し、
実際のモジュールの起動・停止を担当します。in-flight リクエストの完了待ちと
drain のタイムアウトは実行層の責務です。

### 8.7 受け入れ条件

- 4 GB の GPU で、収まるモジュールを GPU、収まらないモジュールを CPU に置いて起動できる。
- 小さい GPU と大きい GPU が混在するクラスタで、`plan_devices` が決定的に配置を返す。
- VRAM 不足時に batch または KV cache を縮小して生成を継続できる。
- OOM でプロセスが異常終了しない。
- 同じモデルを CPU 単機で動かした場合より、小さい GPU を使った方が tokens/sec が高い。
- 実行中に GPU を 1 枚追加すると、再起動なしで新しい配置に切り替わり、スループットが上がる。
- 実行中に GPU を 1 枚取り外しても、drain したレプリカ以外は動き続け、リクエストを落とさない。
- 代替容量が無い状態で GPU を取り外そうとすると、`detach_gpu` がエラーを返し、
  既存の配置と台帳が変わらない。

## 9. 設計上の負債と次の判断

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
7. **API の並行性とバッチ推論**: API は生成ワーカーに接続し、`f32` 推論は
   `BatchRunner` で複数系列をまとめて進める。量子化推論はワーカー内で直列。
   キューは上限付きで、優先度（0..=255）と待ちステップによるエージングで受付順を
   決め、長いプロンプトは `max_prefill_tokens` で分割して他の系列のデコードを
   止めない。購読をやめた系列は `BatchRunner::cancel` で除去し、待ち行列で
   `deadline_steps` を超えた系列は `BatchEvent::Expired` で落とす（API 経由は
   256 ステップ）。`max_batch_tokens` で実行中の KV cache トークン数の合計を
   制限する（API 経由は 4096）。クライアントは `request_id` を付け、
   `DELETE /v1/requests/{id}` で明示的に取り消せる（未受理の分も受理時に落とす）。
   完了したプロンプトは
   `PrefixCache` で保持し、共通 prefix の prefill を省く。キャッシュは
   エントリ数に加えて K/V のバイト数でも制限でき（API 経由は 64 MiB）、
   長いプロンプトでメモリが膨らまない。`GET /metrics` で
   リクエスト数・TTFT・キャッシュヒット・期限切れ数・バッチトークン数・
   保持バイト数・tokens/sec を公開する。Attention のスコア計算は
   ヘッド × 系列で並列化済み（batch ≥ 2 のときだけ）。prefix は `KvColumn`
   （列単位の Arc COW）で非破壊に共有済み（ADR 0010）。次は射影・出力投影の
   費用削減を進める。
8. **GPU バックエンドの接続**: Vulkan は `Backend` を実装し、CLI / API の f32 生成・配信
   から `--backend vulkan` で選べる。add / matmul は GPU。softmax / RMSNorm の
   GPU カーネルも実装したが、ホスト転送込みでは CPU より遅いため `Backend` 経路は
   まだ CPU を使う。次はデバイス常駐テンソルとカーネル融合で転送を減らす。
9. **クレート冒頭コメントの追随**: `nexyra-infer` の「投機的デコード」、
   `nexyra-api` のエンドポイント一覧など、実装より先行・不足した記述が残っている。
   `docs/crates.md` はこの見直しで更新済み。
10. **小さい GPU の自動検出**: `plan_devices`、デバイス台帳、増減、`protocol` v2 での
    GPU 一覧伝達、Vulkan / Level Zero / HIP の VRAM 検出、Vulkan の INT8 / INT4 行列積
    （16×16 タイル）、`QuantizedLinear` / `QuantizedTransformerLm` の `forward_with` は
    実装済み。残るのは Level Zero / HIP の整数カーネル。
11. **GPU 増減の実行層**: `runtime` は `DeviceChange` と `apply_device_update` の
    適用順（prepare → drain → stop → start）まで持つ。実際にモジュールを起動・停止する
    `DeviceExecutor` の実装、in-flight リクエストの完了待ち、drain のタイムアウト、
    追加 GPU のウォームアップが未接続。

## 10. 決定事項

設計判断は [decisions/](decisions/) に ADR として記録します。

- [0001 外部 crate に依存しない](decisions/0001-no-external-deps.md)
- [0002 分散を前提に置く](decisions/0002-distributed-first.md)
- [0003 ワークスペース構成](decisions/0003-workspace-layout.md)
- [0004 分散基盤を横断レイヤーとして扱う](decisions/0004-distributed-substrate.md)
- [0005 分散とスループットを第一優先にする](decisions/0005-throughput-first.md)
- [0006 小さい GPU を一級市民にする](decisions/0006-small-gpu.md)
- [0007 実行中に GPU を増減する](decisions/0007-hot-gpu.md)
- [0008 GPU 台帳をプロトコル v2 で伝達する](decisions/0008-gpu-protocol.md)
- [0009 GPU の INT8 行列積を i32 累積で実装する](decisions/0009-gpu-int8.md)
- [0010 KV cache の共有は列単位の Arc COW にする](decisions/0010-kv-column-cow.md)
- [0011 CPU 量子化推論の行列積は AVX2 とし、参照実装と経路を分ける](decisions/0011-cpu-quant-kernel.md)
