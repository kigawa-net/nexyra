# ロードマップ

各フェーズは「成果物」と「完了条件」で定義します。完了条件を満たすまで次フェーズに進みません。
進捗はこのファイルと README の表を更新して管理します。

## Phase 0 — 骨格（完了）

**成果物**

- Cargo ワークスペースと 28 クレートの雛形
- 設計ドキュメント（アーキテクチャ・クレート・通信・検証）
- CI（fmt / clippy / test / 依存ポリシー検査）

**完了条件**

- `cargo build --workspace` が外部 crate なしで成功する
- CI が main への push と PR で green
- `scripts/check-no-external-deps.sh` が `Cargo.lock` に外部依存を検出しない

## Phase 1 — Core / Tensor（完了）

実装済み:

- `DType`（6 種の定義）・`Shape`・`Strides`・`Tensor`（F32、offset と strides によるビュー）
- `HostAllocator`（free-list・アラインメント・二重解放検出・統計）
- `CpuBackend`（要素演算・matmul・転置・リダクション・活性化・softmax・RMSNorm・LayerNorm）
- x86_64 の AVX2/FMA カーネル（matmul は 4 行 × 16 列のタイル・add/sub/mul/div、実行時検出とスカラーフォールバック）
- 単体テスト 48 件（SIMD 追加後は backend-cpu 31 件）
- 対称量子化（`QuantizedI8` / `QuantizedI4`。テンソルごとのスケール、INT4 は 2 値パック）
- 重みのみ量子化した行列積（`QuantizedI8::matmul` / `QuantizedI4::matmul`、f32 活性 × 整数重み）
- 行ごとの活性量子化（`QuantizedRows`）と INT8 × INT8 → i32 累積（`matmul_i8` / `matmul_activations`）
- 分位点キャリブレーション（`calibrate_scale` / `quantize_with_scale` / `QuantizedRows::quantize_calibrated`）
- INT8 カーネル（`backend-cpu::int8` の内積・行列積。AVX2 の `vpmaddwd` とスカラーフォールバック）
- Kernel Fusion（`matmul + bias + relu` を 1 カーネルに。CPU のスカラー/SIMD と Vulkan の専用パイプライン）
- ベンチマークの自動化（`scripts/bench.sh` が CPU f32・INT8・`--vulkan` で GPU を実行）

**成果物**

- `dtype`（FP64 / FP32 / FP16 / BF16 / INT8 / INT4）
- `Shape` / `Stride` / `Tensor` の論理表現
- CPU スカラーバックエンドの基本演算（add / sub / mul / div / matmul）
- メモリアロケータとメモリプール
- 要素演算・リダクション・活性化・正規化
- ベンチマークの土台（`benchmarks/`）

**完了条件**

- 各演算の参照実装との誤差が許容範囲に収まる（FP32 で 1e-5 目安）
- `cargo test --workspace` と `cargo bench` が通る
- メモリリーク・二重解放が無いことをテストで確認する

## Phase 2 — Autograd（完了）

実装済み:

- `Graph`（define-by-run のノードアリーナ）と `NodeId`
- 演算: add / sub / mul / matmul / transpose / relu / sum_all / mse_loss
- 逆伝播（トポロジカル順・勾配の加算）、`zero_grad`、`truncate`
- `ExecutionPlan`（nexyra-graph）
- SGD（momentum 対応）と AdamW（bias correction・weight decay）
- 勾配クリップ（global norm / value）と学習率スケジュール（constant / warmup / cosine）
- 中心差分による勾配チェック、XOR を学習する統合テスト

**成果物**

- 計算グラフと逆伝播
- SGD・AdamW
- 数値微分との勾配一致テスト

**完了条件**

- 主要演算の解析的勾配が数値微分と一致する
- 小さな MLP が XOR を学習できる
- 勾配チェックを CI で実行する

## Phase 3 — Language Model（完了）

実装済み:

- バイト単位 BPE トークナイザ（学習・encode/decode・特殊トークン・保存/読み込み）
- Transformer 部品: Linear・RMSNorm・Embedding・FeedForward（SiLU）・
  Multi-Head Attention（causal mask）・pre-norm TransformerBlock
- 自動微分の拡張: scale・broadcast_add・softmax・RMSNorm・LayerNorm・
  gather_rows・SiLU・cross entropy（いずれも backward 付き）
- トークンサンプリング（greedy・temperature・top-k・top-p、決定的 PRNG）
- チェックポイントのバイナリ保存・読み込み（CRC-32 による破損検出）
- `TransformerLm`（Embedding → N×Block → final RMSNorm → LM head、tie embeddings 対応）
- `TokenDataset` / `Trainer`（決定的なバッチ化、AdamW、損失平均、チェックポイント連携）
- `Generator`（自己回帰生成、greedy/サンプリング、eos と最大長の制御）
- batch forward（`TransformerLm::forward_batch`、flatten + ブロック対角マスク）
- KV cache（`TransformerLm::forward_step` / `CachedGenerator`。キャッシュありとなしの生成が一致）
- CLI サブコマンド（`nexyra train` / `nexyra generate`、モデルディレクトリの保存・読み込み）
- `nexyra generate --quantized i8|i4 --backend cpu|vulkan`（量子化重み + KV cache で
  自己回帰生成。Vulkan が無い環境では `vulkan` 指定がエラーになる）
- `nexyra serve --quantized i8|i4 --backend cpu|vulkan`（OpenAI 互換 API でも
  同じ量子化経路。`start_server_with` + `InferenceOptions` でライブラリからも指定可能）
- CLI / API の f32 経路でも `--backend vulkan` を選択（`SelectedBackend` が
  `Backend` と `QuantizedMatmul` の両方を実装）
- `nexyra train` の `--schedule`（constant/cosine）・`--warmup`・`--min-lr`・
  `--max-grad-norm`・`--resume`
- 推論用の量子化線形層（`QuantizedLinear`。INT8 / INT4 重み × 行ごとの INT8 活性）
- 量子化 Transformer 推論（`TransformerLm::quantize` / `quantize_i4` →
  `QuantizedTransformerLm::forward` / `forward_with`。射影のみ量子化）と
  KV cache（`QuantizedCache` / `forward_step_with`。全系列 forward と一致）
- 検証損失とベストチェックポイント（`--val-corpus`・`--val-every`・`--save-best`）
- 一気通貫の実例 `cargo run -p nexyra-cli --example tiny_lm`

フォローアップ:

- 生成時のキャッシュ更新を in-place 化（`forward_step`。失敗時は追加分を切り詰めて
  元に戻すため、毎ステップの全体コピーが不要）
- 可変長系列のバッチ（`forward_batch_varlen` / `forward_batched_lengths`。
  パディング + 系列長マスク。2 系列で個別 forward と一致することを検証）

**成果物**

- 独自 BPE トークナイザ（学習・encode/decode）
- Attention・FFN・RMSNorm を用いた Transformer backbone
- LM head と自己回帰生成
- 小規模モデルの事前学習（`examples/`）
- KV cache の基本実装

**完了条件**

- 小規模コーパスで loss が単調に低下する
- 生成結果がトークナイザの往復変換と一致する
- `nexyra-cli` から学習と生成を実行できる

## Phase 4 — GPU Compute（完了）

実装済み:

- SPIR-V ビルダー（nexyra-kernel）: add / mul / relu / scale のモジュールを Rust だけから生成
- Vulkan ローダ（libvulkan.so.1 を dlopen）・インスタンス/デバイス/キューの初期化
- HOST_VISIBLE バッファ、descriptor set、compute pipeline、command buffer、fence
- FP32 add カーネル（`VulkanBackend::add`）。Intel Arc A750 と lavapipe で CPU と完全一致
- FP32 matmul カーネル（`VulkanBackend::matmul`、16×16 スレッドの 32×32 タイル、
  共有メモリ・Workgroup 同期）。端数形状を含む 16 形状で CPU と一致。
  Arc A750 で 256³ 約 90 GFLOP/s、512³ 約 240 GFLOP/s（16×16 タイル比 512³ で約 15% 向上）
- 融合カーネル `relu(A@B + bias)`（`VulkanBackend::matmul_bias_relu`）と
  `relu(A + B)`（`elementwise_add_relu` / `VulkanBackend::add_relu`。残差 + 活性化を 1 回で）
- `nexyra serve`: 保存済みモデルを OpenAI 互換 API（`/v1/completions`）として配信
- batch forward（`TransformerLm::forward_batch`、flatten + ブロック対角マスク）と
  Trainer のバッチ学習（損失は全トークン平均）
- バッファ・descriptor set・command buffer・fence のプール（1000 回の add で
  バッファ確保は 3 本のみ。Arc は submit/fence のレイテンシが支配的で速度は横ばい）
- `add_batch`（最大 256 件ずつ 1 submit にまとめる）と device-local + staging。
  Arc A750 で 1024 要素の add 1000 回が 154 µs/回 → 24 µs/回（6.3 倍）
- 1024³ の評価（`compare_bench`。Arc A750 で 1024³ 約 4.6〜5.0 ms /
  約 430〜465 GFLOP/s、512³ 約 1.1 ms / 約 235 GFLOP/s。CPU 比 512³ で約 7 倍、
  1024³ で約 15〜17 倍）
- CPU/GPU の詳細比較（`compare_bench`。add はホスト転送と submit が支配的で
  CPU の方が速い。matmul は 256³ 以降で GPU が逆転）
- timestamp query（`VulkanBackend::last_kernel_ns`。`timestampPeriod` で ns に変換。
  Arc A750 の 1024³ でカーネル約 3 ms / 全体約 5 ms。固定オーバーヘッドを分離できる。
  `NEXYRA_VULKAN_TIMESTAMPS=0` で無効化）
- `matmul` の BK 比較（`matmul_f32_tile32_bk8` / `_bk32`、`VulkanBackend::matmul_bk8` /
  `matmul_bk32`、`matmul_bk_bench`）。Arc A750 ではカーネル時間はほぼ同等
  （1024³ で 2.9〜3.1 ms）で、既定の BK=16 を維持
- `vec4` 版 add（`elementwise_add_vec4` / `VulkanBackend::add_vec4`）を実装して評価。
  Arc A750 では 1024〜4M 要素で約 2〜8% 遅く、採用せず（`add_vec4_bench`）

検討済み（不採用・保留）:

- ダブルバッファ: 現状の `add_batch` は 1 submit + device-local staging で十分なため保留

- 64×64 レジスタブロッキング（各 4×4）: 256³ では workgroup が 16 個しか出ず、
  Arc A750 で 49–53 GFLOP/s と現行より遅い
- `vec4` 版 add: メモリ帯域律速のため Arc A750 で 2〜8% 遅い

**成果物**

- Vulkan Compute バックエンド（デバイス列挙・バッファ・パイプライン）
- Level Zero のローダとデバイス列挙（`nexyra-backend-levelzero`。`libze_loader` を dlopen）
- Level Zero の要素加算（`levelzero::add`。共有メモリ・SPIR-V モジュール・計算キューで起動。
  ドライバが無い環境は `Unsupported` にフォールバック）
- Level Zero 向け SPIR-V（`Kernel` 実行モデル、`CrossWorkgroup` の関数引数）
- Level Zero の行列積（`levelzero::matmul`、32×32 タイル）と `LevelZeroBackend`
  （`nexyra_compute::Backend`。未対応演算とドライバ不在時は CPU にフォールバック）
- HIP のローダとデバイス列挙・メモリ転送（`nexyra-backend-hip`。`libamdhip64` を dlopen。
  `hipMalloc` / `hipFree` / `hipMemcpyHtoD` / `hipMemcpyDtoH`）
- HIP のモジュール実行（外部 HSACO を `hipModuleLoadData` で読み込み、
  `hipModuleGetFunction` / `hipModuleLaunchKernel` で起動。`hipcc --genco` 前提）
- HIP の行列積ハーネス（`Hip::matmul_hsaco`。A/B/C + m/k/n の契約、
  `kernels/hip/matmul_f32.hip` の参照カーネル、CPU 一致テストとベンチ。
  `NEXYRA_HIP_HSACO` を設定したときだけ実機で実行）
- VRAM 検出（Vulkan / Level Zero / HIP）と `nexyra gpus` コマンド
  （GPU 名と VRAM を TSV で表示。ソフトウェア Vulkan は除外）
- Vulkan の INT8 / INT4 行列積（`matmul_i8` / `matmul_i4`。i32 累積、i8 は u32、
  INT4 重みは 8 個/語にパック。16×16 共有メモリタイル。CPU 参照実装との一致テストと
  `int_matmul_bench`。スケールは呼び出し側で適用）
- Vulkan の `Backend` 接続（add / matmul を GPU、未対応演算は CPU フォールバック。
  `TransformerLm::forward` の CPU 一致テスト）
- Vulkan の softmax / RMSNorm カーネル（GLSL.std.450 の `Exp` / `Sqrt`、
  ワークグループ内リダクション。明示 API `VulkanBackend::softmax` / `rms_norm`。
  ホスト転送込みでは CPU より遅いため Backend 既定は CPU）
- 量子化推論のバックエンド接続（`QuantizedMatmul` と `CpuQuantizedMatmul`。
  `QuantizedLinear::forward_with` / `QuantizedTransformerLm::forward_with` から
  CPU / Vulkan を選択。Vulkan と CPU の logits 一致テスト）
- SPIR-V カーネル（`kernels/vulkan/`）
- CPU バックエンドとの結果一致テスト
- Kernel Fusion の初期実装

**完了条件**

- Vulkan と CPU の出力が許容誤差内で一致する
- 同一演算で CPU より高速であることをベンチマークで示す
- GPU 不在環境では CPU にフォールバックする

## Phase 5 — Distributed Runtime

前倒し・着手済み:

- Nexyra Protocol のフレーム（v2、16 バイトヘッダ、種別、フラグ、ストリーム、
  増分デコーダ、最大 16 MiB。`nexyra-protocol`）
- TCP トランスポート（`Connection::connect/send/recv`、タイムアウト、フレーム境界の復元）
- ストリーム多重化（`MuxConnection`。1 接続で複数ストリーム、受信バッファ 16 MiB）
- テンソルのチャンク転送（`TensorMeta` + `TensorChunk`、最終チャンクフラグ）
- ACK 付きウィンドウ送信（`send_tensor_acked` / `recv_tensor_acked`）と
  タイムアウト再送（`send_tensor_acked_retry`。重複チャンクは ACK のみ返す）
- Hello・ノード情報・ハートビートのペイロード符号化
- ノード管理（参加・離脱・ハートビート・期限切れ・トポロジ。`nexyra-mesh`）
- モジュール配置（メモリ容量・GPU アフィニティ・レプリカ、決定的な貪欲法。
  `nexyra-scheduler`）
- 遅延を考慮した配置（`LatencyTable` / `plan_with_latency`。レプリカを既存レプリカに
  近いノードへ置く。WAN の地理分散の土台）
- ランタイムの再計画（ノード離脱・期限切れで配置を計算し直し、失敗時は旧配置を保持。
  `nexyra-runtime`）
- デバイス台帳と GPU の増減（`attach_gpu` / `detach_gpu` / `replan_devices`。1 ノード複数 GPU、
  安定した GPU ID、旧配置との `DeviceChange` 差分。`nexyra-runtime`）
- GPU 一覧の伝達（`Capabilities::gpus` と `GpuInfo`、`protocol` v2 の NodeInfo、
  `node_join` での台帳への自動登録。`nexyra-mesh` / `nexyra-protocol` / `nexyra-runtime`）
- 差分の適用順（`apply_device_update` と `DeviceExecutor`。prepare → drain → stop → start。
  prepare 失敗時は停止しない。`nexyra-runtime`）
- 並行実行（`runtime::run_parallel`。固定ワーカーで独立ジョブを実行し提出順に結果を返す）
- リング型の集合通信（`RingLink` 上の AllReduce sum・AllGather・Broadcast。
  `nexyra-collective`）と、TCP 上の `FrameLink`（2 ランクの AllReduce を実機で検証）
- データ並列の勾配同期（`nexyra-train::all_reduce_gradients`。パディング込みで
  勾配を平均し、TCP 上の 2 ランクで検証）
- `Trainer::run_distributed`（各自のデータで backward → 勾配平均 → optimizer。
  TCP 2 ランクで同一パラメータになることを検証）
- 分散評価（`Trainer::evaluate_distributed`。シャードの損失をトークン数で重み付けして平均）
- 分散チェックポイント（`Trainer::run_distributed_with_checkpoint`。rank 0 の
  チェックポイントを全ランクへ配り、各ランクがローカルに保存。共有ストレージ不要）
- 3 ランクのデータ並列学習と、rank 0 のチェックポイントからの再開（TCP で検証）
- TCP 上の 3 ランク AllReduce の検証
- ローカルストレージ抽象（`Store` / `LocalStore`、原子的書き込み）
- チェックポイント形式 v1（名前付き f32 テンソル、リトルエンディアン、CRC-32）
- 輻輳制御（`CongestionWindow` の AIMD と `send_tensor_acked_adaptive`。ACK で増加、
  タイムアウトで半減・最小へ戻す）
- チャンク暗号化（ChaCha20-Poly1305 AEAD。RFC 8439 のテストベクトルで検証、
  `send_tensor_encrypted` / `recv_tensor_encrypted` がチャンクごとに暗号化）
- 分散テンソルの分割・再結合（`tensor::split` / `tensor::concat`。任意軸、端数は先頭シャードへ）
- 分割テンソルの再配置（`all_to_all_mesh`。直接リンク `MeshLink` でチャンクを転置。
  4 ランクのメモリ実装で検証）
- WAN 向けの集合通信（`ReliableFrameLink`。ACK・再送・AIMD 輻輳制御を
  バックグラウンド送受信スレッドで行い、2 ランクの AllReduce を TCP で検証）
- 非同期チェックポイント保存（`Trainer::save_async`。パラメータ複製後に別スレッドで
  書き込み、学習を止めない。round-trip をテスト）
- 鍵共有（X25519。RFC 7748 のテストベクトルで検証）
- SHA-256 とセッション鍵派生（`sha256` / `derive_session`。共有値 + ラベルから AEAD の鍵とノンス）
- X25519 ハンドシェイク（`handshake` / `Session`。公開鍵交換 → セッション鍵 → 暗号化テンソル転送）
- Ed25519 署名（RFC 8032 のテストベクトルで検証）と署名付きハンドシェイク
  （`handshake_authenticated`。相手の署名鍵を検証。事前共有した鍵との一致も要求可能）

- 4 ランクのデータ並列学習（TCP のリングでパラメータ一致を検証）

残り（環境依存）:

- 実機のノード障害・ネットワーク断を含む復旧試験（チェックポイント再開と
  ランク再起動はテスト済み）

**成果物**

- Nexyra Protocol（フレーム・多重化・フロー制御・チャンク転送）
- P2P の参加・離脱・トポロジ把握
- 分散テンソルと集合通信（AllReduce / AllGather / Broadcast）
- 2〜4 ノードでの分散学習
- チェックポイントと障害復旧

**完了条件**

- 2 ノードで学習が完了し、単機と同等の loss 曲線になる
- ノードを 1 台落としても学習が再開する
- 通信量・RTT・待機時間を計測できる

## Phase 6 — Dynamic Neural Graph（完了）

実装済み:

- Neural Router のルーティング計算（`RouterConfig` / `route`。softmax → top-k →
  再正規化、同値は Expert 番号の小さい方）と負荷分散損失
- 学習済みゲート付き Router（`Router::init/logits/routing`。`neural::Linear` の
  `[tokens, hidden] → [tokens, experts]` を top-k に変換）
- ゲート学習用の微分可能な負荷分散補助損失（`Router::aux_loss`）
- 動的計算深度（`DepthPolicy::choose_depth`。難易度と計算予算からステップ数を決定。
  `run_with_depth` で決めた回数だけ任意のステップを繰り返す）
- Expert 混合層（`Moe`。ゲート top-k の重み付きで全 Expert を同一デバイスで計算。
  出力からゲートへの勾配は流れないため、ゲートは `aux_loss` で学習する）
- dispatch/combine（`Moe::forward_dispatched`。`gather_rows` で Expert ごとにトークンを集め、
  `scatter_add_rows` で戻す。`scatter_add_rows` は autograd の演算として追加）
- Expert の重み転送（`Moe::export_params` / `import_params` と `send_tensors` / `recv_tensors`）
- 潜在表現の整合性損失（`latent_consistency_loss`。2 つの潜在表現の MSE、両方へ勾配が流れる）
- Expert 混合層の補助損失（`Moe::aux_loss`。`load_balance_loss` を共通化し、ゲートへ勾配）
- モジュール単位の学習ループ（`forward_dispatched` + MSE + `aux_loss` を SGD で 80 ステップ回し、
  損失が 40% 以上下がることをテストで検証）
- ランク間の Expert 配置とトークン転送（`ExpertPlacement` / `exchange_tokens`。
  `TokenLink` のメモリ実装で 3 ランク、`TcpTokenLink` で 2 ランクの転送を検証。
  配置に従ってトークン行を所有者へ送り、結果を重み付きで合成）

**成果物**

- Neural Router によるモジュール選択
- 動的な計算深度（入力難易度・計算予算に応じた反復）
- ランク間の Expert 配置とトークン転送、モジュール単位の学習
- モジュール単位の学習と整合性チェック

**完了条件**

- 難易度に応じて計算深度が変化することを計測で示す
- モジュールを 1 つ追加しても既存の出力品質が劣化しない
- Router の判断根拠をログから追跡できる

## Phase 7 — WAN Optimization

前倒し・着手済み:

- 疑似 WAN 遅延下の AllReduce 計測（`nexyra-collective` の `wan_all_reduce`。
  3 ランク・48k floats で、遅延 1 ms/メッセージ → 4.6 ms（40 MiB/s）、
  50 ms → 202 ms（0.9 MiB/s）。遅延に対してほぼ線形）
- ノード離脱から再配置までの時間計測（`nexyra-runtime` の `recovery_bench`。
  4 ノード・2 モジュールで avg 約 1.4 µs、max 約 4.4 µs。ネットワークと
  チェックポイント復旧は含まない）
- 異種 GPU バックエンド（Vulkan / Level Zero / HIP）の基盤。Level Zero は
  CPU フォールバック付きで `Backend` に接続済み。Vulkan と Level Zero の
  add / matmul が一致することをテストで検証

**成果物**

- 潜在表現の圧縮・活性化量子化
- 地理分散を想定した配置と経路選択
- 異種 GPU バックエンド（Level Zero / HIP）
- 障害復旧時間の短縮

**完了条件**

- WAN 相当の遅延・帯域でスループットが目標を満たす
- ノード離脱から復旧までの時間を計測できる
- 異種バックエンド間で数値結果が一致する

## Phase 8 — Large Language Model

前倒しで実装済み:

- OpenAI 互換 API サーバーの最小実装（`nexyra-api`）: `/v1/models`、`/v1/completions`、
  `/health`。HTTP/1.1 と JSON は自前実装。`Completer` トレイトでモデルを差し替える
- `nexyra serve` で保存済みモデルを配信（CLI が `Completer` を実装。生成は専用ワーカーが
  `BatchRunner` でバッチ処理し、量子化は直列）
- SSE ストリーミング（`"stream": true`、chunked、CLI はトークン境界の UTF-8 を保持して配信）
- Bearer 認証（`ApiConfig::with_token` / `Server::bind_with_config`。`/health` は除外。
  トークン比較は定数時間）と keep-alive（`Connection: keep-alive` で複数リクエストを処理）
- `/v1/chat/completions`（messages を本文に連結して completion に変換。非ストリーミングと
  SSE の `chat.completion.chunk` に対応）
- `GET /metrics`（Prometheus テキスト。リクエスト数・応答結果・トークン数・TTFT・
  バッチ稼働率・KV/prefix キャッシュのヒット・tokens/sec）
- `DELETE /v1/requests/{id}` による実行中リクエストの取り消し（`request_id` 指定）

**成果物**

- 大規模事前学習
- Expert 拡張と長期記憶
- OpenAI 互換 API
- 運用向けの CLI・監視

**完了条件**

- 目標パラメータ規模のモデルが学習できる
- API 経由でストリーミング生成ができる
- 検証マトリクス（[testing.md](testing.md)）の全項目を計測できる

## 横断課題 — 分散とスループット

Phase 7 / 8 の完了条件とは別に、スループットを主指標として次の順で進めます
（[architecture.md](architecture.md) 7 章、[ADR 0005](decisions/0005-throughput-first.md)）。

| 順 | 作業 | 完了条件 |
| --- | --- | --- |
| 1 | API の直列化解除と continuous batching | batch 8 の tokens/sec が batch 1 の 3 倍以上（単機）。生成ワーカー・上限付きキュー・購読解除時のキャンセル・優先度とエージング・分割 prefill・待ち切れ（`deadline_steps`）・デコード込みのトークン予算（`max_batch_tokens`）・明示的なキャンセル API（`DELETE /v1/requests/{id}`）は実装済みで、残りは性能改善。実測は行列積のタイル化後、small で batch 8 が batch 1 の 2.2 倍、medium で 2.1 倍（`benchmarks/models/matmul_kernel.md`） |
| 2 | `forward_step_batch` と KV cache プール | 複数系列の生成が個別生成と一致し、バッチ稼働率を計測できる。途中追加の `BatchRunner`、完了系列の cache 再利用（`KvCachePool`）、プロンプト prefix の再利用（`PrefixCache`、エントリ数とバイト数の上限）と、同じ prefix の同時リクエストでの共有（`clone_longest` と `KvColumn`、ADR 0010）も動く（`forward_step_batch`・`LmBatchCache`・`CachedBatchGenerator`・`BatchRunner`・`KvCachePool`・`PrefixCache` は実装済み。ブロック単位のページングは読み出しが 1.36〜1.65 倍遅くなるため採用しない（ADR 0010）） |
| 3 | Vulkan の `Backend` 接続（Level Zero と選択可能に） | CLI / API からバックエンドを選択でき、CPU と数値一致 |
| 4 | VRAM 検出（Vulkan / Level Zero / HIP 実装済み。`mesh` / `protocol` v2 伝達と `runtime` の増減も実装済み） | 4 GB GPU で GPU/CPU に分割して起動でき、OOM 時に縮小再試行できる |
| 5 | 勾配バケットと AllReduce オーバーラップ | 4 ランクでスケーリング効率 70% 以上 |
| 6 | 帯域・負荷を考慮した配置 | レプリカ数と帯域を入力にした配置をテストで検証 |
| 7 | Pipeline 並列（WAN） | 2 ランクで計算と転送がオーバーラップする |
| 8 | 転送時圧縮・量子化 | 精度予算内で転送量が削減される |
| 9 | 自動復旧・エラスティック増減（GPU の増減と差分適用順は `runtime` まで実装済み） | ノード離脱から自動再開までの時間、GPU 増減で落としたリクエスト数を計測 |

数値目標は暫定で、`benchmarks/` の実測に合わせて更新します。

## 未解決の課題

- モジュール間の潜在表現の互換性をどう保つか（Phase 6）
- WAN での実用性（帯域・遅延・パケット損失）の検証（Phase 7）
- 分散学習の収束性（Phase 5）
- 独自アーキテクチャの有効性をどう比較評価するか（Phase 6 以降）
