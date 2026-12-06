# クレート一覧

各クレートは 1 つの責務に絞り、依存は下位レイヤーにだけ向けます。
`[dependencies]` は `Cargo.toml` に記載済みで、この表と一致させます。
分散基盤（`mesh` / `protocol` / `collective` / `storage` / `checkpoint` /
`scheduler` / `runtime`）は単一レイヤーではなく横断クレートとして扱います
（[0004](decisions/0004-distributed-substrate.md)）。

## 基盤

| クレート | 責務 | 依存 | 実装フェーズ |
| --- | --- | --- | --- |
| `nexyra-core` | 共通型・エラー・識別子・バージョン情報 | なし | 1 |
| `nexyra-memory` | ホストアロケータ・メモリプール | core | 1 |
| `nexyra-compute` | バックエンド抽象（Device・Buffer・Queue）・量子化行列積 `QuantizedMatmul` とそのポータブルな参照実装（スカラー） | core | 1 |
| `nexyra-kernel` | カーネル記述・SPIR-V 組み立て・起動設定 | core | 1 |

## テンソルと自動微分

| クレート | 責務 | 依存 | 実装フェーズ |
| --- | --- | --- | --- |
| `nexyra-tensor` | shape・stride・dtype・基本演算・量子化・分割/結合 | core, memory, compute | 1 |
| `nexyra-autograd` | 逆方向自動微分・勾配（推論の演算は連続テンソルを借用） | core, tensor, compute | 2 |
| `nexyra-graph` | 動的計算グラフ・実行計画 | core, tensor, autograd | 2 |
| `nexyra-tokenizer` | 独自 BPE（学習・encode/decode・保存） | core | 3 |

## モデル

| クレート | 責務 | 依存 | 実装フェーズ |
| --- | --- | --- | --- |
| `nexyra-neural` | Embedding・Linear・RMSNorm・FeedForward・Attention（スコア計算は rayon で並列）・TransformerBlock・KV cache の保持と共有（`KvColumn`、列単位の Arc COW）・量子化線形層（`forward_with`） | core, tensor, graph, memory, compute, autograd, rayon | 3 |
| `nexyra-router` | Router・MoE・計算深度・Expert 配置とトークン転送・整合性損失 | core, neural, graph, compute, tensor, protocol | 6 |
| `nexyra-lm` | backbone と LM head、KV cache、batch forward、バッチ KV cache（`forward_step_batch`）、完了系列の再利用（`KvCachePool`）、最長共通 prefix の再利用（`PrefixCache`、エントリ数とバイト数の上限、エントリを消さない `clone_longest`）、量子化 Transformer（`forward_with` / `forward_step_with`） | core, tensor, neural, tokenizer, compute, autograd | 3 |
| `nexyra-optimizer` | SGD・AdamW・勾配クリップ・学習率スケジュール | core, tensor, autograd | 2 |

## 学習と推論

| クレート | 責務 | 依存 | 実装フェーズ |
| --- | --- | --- | --- |
| `nexyra-train` | 学習ループ・検証・分散学習・チェックポイント連携 | core, tensor, graph, neural, optimizer, checkpoint, collective, lm, tokenizer, autograd, compute, storage | 3 / 5 |
| `nexyra-infer` | 自己回帰生成・KV cache 生成・バッチ生成（`CachedBatchGenerator`）・簡易 continuous batching（`BatchRunner`、キャンセル・prefix 再利用・優先度とエージング・分割 prefill）・サンプリング | core, tensor, graph, neural, router, lm, memory, tokenizer, compute, autograd | 3 |
| `nexyra-api` | OpenAI 互換 API（HTTP/1.1・JSON・SSE を自前実装、`priority`・`request_id` 拡張、`/metrics`、`DELETE /v1/requests/{id}`） | core, infer, lm, tokenizer | 8（前倒し実装済み） |

## 分散

| クレート | 責務 | 依存 | 実装フェーズ |
| --- | --- | --- | --- |
| `nexyra-mesh` | ノード管理・参加と離脱・ハートビート・トポロジ・GPU 一覧 | core | 5 |
| `nexyra-protocol` | フレーム・シリアライズ（v2）・多重化・テンソル転送・暗号 | core, mesh | 5 |
| `nexyra-collective` | AllReduce・AllGather・Broadcast・AllToAll・TCP リンク | core, tensor, mesh, protocol | 5 |
| `nexyra-storage` | ローカル・分散ストレージ抽象 | core | 5 |
| `nexyra-checkpoint` | チェックポイント保存・復旧 | core, tensor, storage | 5 |
| `nexyra-scheduler` | モジュール配置（メモリ・GPU アフィニティ・遅延・GPU/CPU デバイス・複数 GPU） | core, graph | 5 |
| `nexyra-runtime` | メンバーシップ・再配置・GPU 台帳と増減・差分適用・並行実行 | core, graph, scheduler, mesh, protocol, collective, checkpoint | 5 |

## バックエンド

GPU バックエンドは `unsafe` を許可し、OS・GPU ドライバ API の呼び出しを閉じ込めます。
外部 crate のバインディングは使わず、必要なシンボルは自前で宣言します。

| クレート | 対象 | 依存 | 状態 | 実装フェーズ |
| --- | --- | --- | --- | --- |
| `nexyra-backend-cpu` | 汎用 CPU（スカラー / AVX2。f32 matmul は 4×16 タイル、量子化は AVX2 `dot` と SSE2 ニブル展開） | core, memory, compute, kernel, tensor | 実装済み | 1 |
| `nexyra-backend-vulkan` | Intel / AMD / NVIDIA | core, compute, kernel, backend-cpu | add・matmul・融合カーネル・VRAM 検出・INT8 / INT4 行列積・softmax / RMSNorm・`Backend`（未対応演算は CPU フォールバック） | 4 |
| `nexyra-backend-cuda` | NVIDIA（Driver API） | core, compute, kernel | FFI の骨格のみ | 4 |
| `nexyra-backend-levelzero` | Intel | core, compute, kernel, backend-cpu | add・matmul（CPU フォールバック付き）・VRAM 検出 | 7 |
| `nexyra-backend-hip` | AMD | core, compute, kernel | デバイス列挙・転送・HSACO 起動・VRAM 検出 | 7 |

## ツール

| クレート | 責務 | 依存 | 実装フェーズ |
| --- | --- | --- | --- |
| `nexyra-cli` | CLI エントリポイント・モデル保存/読み込み・合成ルート・GPU 検出・API 配信の生成ワーカー（`BatchRunner` 接続）とメトリクス | core, api, train, infer, runtime, autograd, backend-cpu, backend-vulkan, backend-levelzero, backend-hip, compute, lm, storage, tokenizer | 3 |

## 追加時のルール

1. 既存クレートで責務を表現できないことを先に確認する
2. 依存は下位レイヤーにだけ張る（循環は ADR で扱う）
3. 外部 crate は追加しない（[0001](decisions/0001-no-external-deps.md)）
4. 追加したらこの表と `docs/architecture.md` の依存グラフを更新する
5. 骨格の間は `scripts/check-crate-layout.sh` が表と実際の構成を照合する
