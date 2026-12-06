# 検証

成果を主観で判断しないため、フェーズごとに測定方法と合格条件を決めてから実装します。
この文書は測定の入り口で、実測値は `benchmarks/` と CI のレポートに残します。

## 1. 検証マトリクス

| 分類 | 指標 | 測定方法 | 合格条件（初期案） |
| --- | --- | --- | --- |
| モデル精度 | Perplexity / Loss | 固定の検証データで評価 | 学習が進むにつれて単調に改善する |
| モデル精度 | ベンチマーク | タスク別の正答率 | 同規模の参照実装と比較して妥当な範囲 |
| 学習性能 | Tokens/sec | 学習ループ内で計測 | フェーズごとに基準値を更新する |
| 学習性能 | 収束速度 | 目標 loss までのステップ数 | 参照実装と同等以上 |
| 推論性能 | Tokens/sec（batch 別） | batch 1 / 8 / 32 の生成スループット | バックエンド・バッチごとに記録し、batch 8 で batch 1 の 3 倍以上（暫定）。CPU の AVX2 タイル化後は small 2.2 倍・medium 2.1 倍（`benchmarks/models/matmul_kernel.md`） |
| 行列積カーネル | AVX2 タイルと参照実装 | `kernel_bench` で 1〜64 行の形状を同一プロセス内で交互に計測 | 4 行以上で 3 倍前後（8×256×256 で 3.87 倍）、`m = 1` は横ばいで値が一致する |
| 推論性能 | TTFT p50 / p95 | 最初のトークンまでの時間 | バッチサイズ・系列長別に記録する |
| 推論性能 | グラフ演算の費用 | `ops_bench` で `gather_rows` / `rms_norm` / `softmax` / `silu` を計測 | 連続テンソルは借用され、埋め込みの行引きが表全体をコピーしない |
| 推論性能 | Attention スコアの並列化 | `decode_bench` を変更前後のバイナリで交互に走らせて中央値を取る | batch 8 で small 1.65 倍・medium 1.33 倍（`benchmarks/models/attention_parallel.md`）。batch 1 は並列化しない |
| 推論性能 | バッチ稼働率 / KV cache 使用率 | scheduler と cache pool のメトリクス | 稼働率を記録し、ボトルネックを特定できる |
| 分散性能 | スケーリング効率 | 2 / 4 / 8 ランクの単機比スループット | 4 ランクで 70% 以上（暫定） |
| 通信性能 | 転送量・RTT・露出通信時間 | Protocol のメトリクス | 学習ステップ時間の 20% 未満（暫定） |
| メモリ効率 | RAM / VRAM 使用量 | アロケータの統計 | リークが無く、上限を超えない |
| メモリ効率 | VRAM ピーク | GPU アロケータのピーク値 | 検出した VRAM 予算を超えない（4 GB GPU を含む） |
| 小さい GPU | 配置の成否 | `plan_devices` の結果と実起動 | 4 GB GPU で GPU / CPU に分割して起動できる |
| 小さい GPU | OOM 縮小再試行 | OOM を注入し、batch・KV cache を下げて再試行 | プロセスが落ちず、縮小後に生成が継続する |
| 小さい GPU | Tokens/sec | 同じモデルを CPU 単機と小 GPU で比較 | 小 GPU の方が高い |
| GPU 増減 | 再配置時間 | `attach_gpu` / `detach_gpu` の実行から差分適用まで | 目標時間内に完了し、増設は再起動なし |
| GPU 増減 | 停止したレプリカ数 | 増減前後の `DeviceChange` | 減設では対象 GPU 上のレプリカだけ、増設では 0 に近い |
| GPU 増減 | 落としたリクエスト数 | drain 中のリクエストを数える | 0（強制終了しない） |
| GPU 増減 | GPU 一覧の伝達 | `NodeInfo` v2 の roundtrip と `node_join` | 台帳に同じ ID・VRAM で載る |
| GPU 増減 | 差分の適用順 | `apply_device_update` と記録用 executor | prepare → drain → stop → start。prepare 失敗時は停止しない |
| GPU 増減 | VRAM 検出 | `VulkanBackend::vram_bytes` / `detect_devices`、Level Zero / HIP の `memory_info` | device-local / 総メモリが返り、`GpuInfo` を作れる |
| GPU 増減 | GPU 検出 CLI | `nexyra gpus` | 実機の GPU 名と VRAM が TSV で出る（ソフトウェア Vulkan は出ない） |
| GPU 量子化 | INT8 / INT4 行列積 | `VulkanBackend::matmul_i8` / `matmul_i4` と CPU 参照 | i8 × i8 / i8 × i4 → i32 が一致（パック境界でない列数と 0 次元を含む） |
| GPU 量子化 | INT8 / INT4 タイル化 | `int_matmul_bench` で 256³ / 512³ / 1024³ を計測 | Arc A750 で 512³ が約 1.5〜1.9 ms（タイル化前は約 4.0〜7.5 ms） |
| GPU Backend | Vulkan の `Backend` 接続 | `TransformerLm::forward` を CPU と Vulkan で比較 | logits が 1e-3 以内で一致（add / matmul は GPU、正規化等は CPU） |
| CLI / API | f32 の Vulkan 選択 | `generate --backend vulkan` と `start_server_with`（quantized なし）を実行 | 生成が決定的で、通常・ストリーミング API が応答する |
| バッチ推論 | `forward_step_batch` | 3 系列・4 ステップをバッチで進め、系列ごとの `forward_step` と比較 | 各ステップの logits が 1e-5 以内で一致し、エラー時に cache が戻る |
| バッチ生成 | `CachedBatchGenerator` | 長さの違う 3 プロンプトを greedy で生成し、個別の `CachedGenerator` と比較 | トークン列が一致し、`max_seq_len` で打ち切り、再実行も決定的 |
| バッチ実行 | `BatchRunner` | `max_batch` を超えるリクエストを積み、途中追加・eos・不正入力を確認 | 個別生成とトークン列が一致し、実行中の系列数が `max_batch` を超えない |
| API バッチ | `serve` の生成ワーカー | 6 接続から同時に同じプロンプトを送り、貪欲生成の結果を比較 | 全リクエストが 200 で、結果が単発実行と一致する |
| キャンセル | `BatchRunner::cancel` | 実行中と待機中の系列を取り消し、残りを最後まで生成する | 取り消した数が正しく、cache が詰められてプールへ戻り、残りの結果が個別生成と一致する |
| prefix 再利用 | `PrefixCache` / `BatchRunner::with_prefix_cache` | 同じ prefix を持つプロンプトを続けて生成し、個別生成と比較 | ヒットし、残りだけの prefill でもトークン列が個別生成と一致する |
| prefix バイト予算 | `PrefixCache::with_bytes_budget` | 1 件分のバイト数を予算にして 2 件目を挿入し、予算超過の長い cache も試す | 古い方だけが追い出され、予算内の合計バイト数が保たれ、1 件で超える cache は保存されない |
| 共通 prefix | `PrefixCache::clone_longest` | 先頭だけ共通するプロンプト（`1,2,6,6` と `1,2,3`）で再利用する | LCP の長さだけ cache が返り、共通部分が無ければミスする |
| prefix の同時共有 | `batch_runner_shares_prefix_between_concurrent_requests` と `prefix_cache_shares_entry_across_concurrent_users` | 完了した後、同じ prefix を持つ 2 本を同時に投げる | 2 本とも prefix をヒットさせ、結果が個別生成と一致する（取り出しが破壊的だと 2 本目がミスする） |
| KV cache の表現 | `kv_cost` で連続 `Vec` と `KvColumn` を同一プロセス内で交互に計測（順番をラウンドごとに回転して最小値） | スコア計算・追記・共有中の複製を比べる | スコア計算は 1.0 倍。ブロック走査は 1.36〜1.65 倍遅いので採用しない（`benchmarks/models/kv_column.md`） |
| prefix 切り詰め | `LmCache::truncate` | 途中まで prefill した cache を切り詰めて続きを計算 | フルで計算した logits と 1e-5 以内で一致し、長さ以上では変化しない |
| 優先度 | `BatchRunner` の待ち行列 | 低優先度を先に積み、後から高優先度を積んで受付順を比べる | 高優先度が先に受付され、最終結果はどちらも個別生成と一致する |
| エージング | `BatchRunner` の待ち行列 | 待った低優先度と後着の同優先度を比べる | 待った方が先に受付され、飢えない |
| 待ち切れ | `BatchRequest::with_deadline_steps` | 期限付きの低優先度を積み、`max_batch` を埋めて待たせる | 期限を超えたステップで `BatchEvent::Expired` が 1 回だけ返り、他の系列は最後まで生成される |
| キャンセル API | `DELETE /v1/requests/{id}` | `request_id` 付きで生成を開始し、取り消してから接続を読む | 取り消しは 200 で `cancelled:true`、対象の接続は 500 か 200 で閉じ、完了後の再取り消しも 200 |
| トークン予算 | `BatchRunner::with_budget` | 予算 15 にプロンプト 5・生成 5 の 3 本を積む | 2 本だけ受付され、3 本目は完了後に受付されて全系列が個別生成と一致する |
| 予算超過の単独要求 | `BatchRunner::with_budget` | 予算を超える 1 本だけを積む | 実行が空なら 1 本は通り、最後まで生成される（飢えない） |
| 分割 prefill | `BatchRunner::with_limits` | 5 トークンのプロンプトを 1 ステップ 2 トークンで prefill する | 途中では active に入らず、完了後の生成が個別生成と一致する |
| prefill とデコードの併走 | `BatchRunner::with_limits` | 短い系列の生成中に長いプロンプトを分割 prefill する | 同じステップで短い系列のトークンが出て、最終結果も一致する |
| prefill キャンセル | `BatchRunner::cancel` | prefill 途中の系列を取り消す | prefill から消えて cache がプールへ戻り、idle になる |
| メトリクス | `GET /metrics` | 同じプロンプトを 2 回生成した後に Prometheus テキストを取得する | リクエスト数・成功応答・生成トークン数・TTFT 件数と `+Inf` バケットが期待値、prefix 再利用トークン・prefix 保持バイト数・ステップ時間・tokens/sec が正、未実装の Completer では 404 |
| KV cache 再利用 | `KvCachePool` | 3 トークンを prefill した cache を返却し、再取得して K/V が空・容量が残ることを確認 | 再取得がヒットし、確保済み容量を引き継ぎ、上限 0 では保持しない |
| GPU カーネル | softmax / RMSNorm | `softmax_f32` / `rms_norm_f32` を CPU と比較し、`compare_bench` で時間を計測 | 値が 1e-4 以内で一致。2048² で GPU は 11.6 / 12.5 ms、CPU は 11.1 / 5.3 ms（明示 API のみ） |
| GPU 量子化 | 量子化推論の接続 | `QuantizedTransformerLm::forward_with` で CPU / Vulkan を比較 | logits が 1e-4 以内で一致 |
| GPU 量子化 | 量子化 KV cache | `QuantizedCache` でプロンプト + 1 トークンずつ伸ばし、全系列 forward と比較 | 最終行の logits が 1e-5 以内で一致（i8 / i4） |
| CPU 量子化 | カーネル単体の比較 | `quant_bench` でスカラー参照と AVX2 を同一プロセス内で交互に 31 回計る | i8 は 5.3 倍、i4 のニブル展開は SSE2 化で 213µs → 14µs（`benchmarks/models/quant_cpu.md`） |
| CPU 量子化 | デコード 1 ステップの前後比較 | `quant_decode_bench` を変更前後のバイナリで交互に 11 回走らせて中央値を取る | i8 が 1.6〜2.9 倍、i4 が 3.6〜6.9 倍。f32 の `decode_bench` は変わらない |
| CLI 量子化 | `generate --quantized i8|i4` | `train` した小モデルから CPU で生成、フラグ経由でも実行 | i8 / i4 とも決定的で `max_seq_len` で打ち切られる |
| API 量子化 | `serve --quantized i8|i4` | `start_server_with` で i8 / i4 のサーバーを起動し、通常・ストリーミング・max_tokens 0 を確認 | HTTP 200、greedy は決定的、SSE が `[DONE]` で終わる |
| 耐障害性 | 復旧時間 | ノード停止から再開まで | 目標時間内に再開する |
| 拡張性 | モジュール追加時の性能変化 | 追加前後の比較 | 既存品質を劣化させない |
| 数値精度 | 演算誤差・勾配誤差 | 参照実装・数値微分との比較 | FP32 で 1e-5 目安 |

## 2. 数値精度

- 各 dtype の許容誤差をテストに埋め込む
- FP32 の参照実装を用意し、FP16 / BF16 / INT8 / INT4 は FP32 との差分で評価する
- 勾配は数値微分（中心差分）と比較する
- 演算順序の違いで結果が変わるため、リダクションは許容誤差を広めに設定する

## 3. ベンチマークの置き場所

- マイクロベンチマーク: `benchmarks/micro/`（行列積は `benchmarks/models/matmul_kernel.md`、グラフ演算は `benchmarks/models/ops_borrow.md`）
- モデル規模のベンチマーク: `benchmarks/models/`（バッチ推論・デコード 1 ステップ・行列積）
- 分散ベンチマーク: `benchmarks/distributed/`（Phase 5 以降）

測定条件（CPU・GPU・メモリ・OS・コミット）を必ず記録します。

## 4. CI で回すもの

- ユニットテスト（数値精度を含む）
- 依存ポリシーの検査
- クレート構成の検査
- フォーマットと clippy

時間のかかるベンチマークは CI では実行せず、手元または専用ランナーで実行して結果を残します。

## 5. 記録の形式

測定結果は次の形で残します。

```text
日時:
コミット:
環境: CPU / GPU / RAM / OS
対象: 演算またはモデル
条件: 入力サイズ・バッチ・dtype
結果: 数値と単位
比較: 前回・参照実装との差
```

比較できない数値は記録しません。

## 6. スループットの測り方

- 推論は同じプロンプト長・生成長で batch 1 / 8 / 32 を比較する。
- 学習は同じモデル・バッチ・ステップ数で 1 / 2 / 4 ランクを比較する。
- スケーリング効率 = ランク N のスループット / (N × 1 ランクのスループット)。
- 露出通信時間は、通信待ちで計算が止まった時間をステップ時間で割った値。
- 数値は `benchmarks/` に残し、条件（CPU・GPU・ネットワーク・コミット）を併記する。

## 7. 小さい GPU の測り方

- 対象は 4〜8 GB の discrete GPU、integrated GPU、CPU だけのノード。
- VRAM ピークはバックエンドのアロケータから取得し、検出した予算と比較する。
- VRAM の検出値は `VulkanBackend::vram_bytes`（device-local ヒープの合計）、
  Level Zero の `memory_info`、HIP の `memory_info` を使い、
  実際に確保できる量と大きく乖離しないことを確認する。
- 4 GB GPU で「GPU に収まるモジュール + CPU に逃がすモジュール」を同時に動かし、
  `plan_devices` の配置どおりに起動するかを確認する。
- OOM は人為的に注入する。batch 縮小 → KV cache 縮小 → CPU オフロード → 別ノードの
  順に試し、プロセスが落ちずに生成が継続することを合格とする。
- Tokens/sec は CPU 単機と小 GPU で同じモデル・同じ条件にして比較する。
  小 GPU を使った方が遅い場合は、配置か量子化のどちらかが間違っているとみなす。
- 量子化の効果は、INT8 / INT4 ごとに VRAM ピークと精度（Perplexity）の両方で記録する。

## 8. GPU 増減の測り方

- 増設は、実行中に `attach_gpu` を呼び、再配置と起動が終わるまでの時間を測る。
  再起動なしで新しい GPU が使われ、tokens/sec が上がることを合格とする。
- 減設は、対象 GPU のレプリカを drain してから `detach_gpu` を呼ぶ。
  対象以外のレプリカが動き続け、落としたリクエストが 0 であることを合格とする。
- `DeviceChange` の `Added` / `Removed` の数と、実際に起動・停止したレプリカ数が一致することを確認する。
- `apply_device_update` の適用順が prepare → drain → stop → start であることを記録する。
  prepare が失敗したときに、drain も stop も呼ばれないことを確認する。
- 代替容量が無い状態で `detach_gpu` を呼び、エラーになること、台帳と配置が変わらないことを確認する。
- 1 ノードに GPU を 2 枚挿し、1 枚を外しても残りの GPU の ID と配置が変わらないことを確認する。
- ノード離脱・期限切れで、デバイス台帳からもノードが消えることを確認する。
