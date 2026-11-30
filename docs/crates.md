# クレート一覧

各クレートは 1 つの責務に絞り、依存は下位レイヤーにだけ向けます。
`[dependencies]` は `Cargo.toml` に記載済みで、この表と一致させます。

## 基盤

| クレート | 責務 | 依存 | 実装フェーズ |
| --- | --- | --- | --- |
| `nexyra-core` | 共通型・エラー・識別子・バージョン情報 | なし | 1 |
| `nexyra-memory` | アロケータ・メモリプール・デバイスメモリ | core | 1 |
| `nexyra-compute` | バックエンド抽象（Device・Buffer・Queue） | core | 1 |
| `nexyra-kernel` | カーネル記述と起動インターフェース | core | 1 |

## テンソルと自動微分

| クレート | 責務 | 依存 | 実装フェーズ |
| --- | --- | --- | --- |
| `nexyra-tensor` | shape・stride・dtype・基本演算・量子化 | core, memory, compute | 1 |
| `nexyra-autograd` | 逆方向自動微分・勾配 | core, tensor | 2 |
| `nexyra-graph` | 動的計算グラフ・実行計画 | core, tensor, autograd | 2 |

## モデル

| クレート | 責務 | 依存 | 実装フェーズ |
| --- | --- | --- | --- |
| `nexyra-neural` | Attention・SSM・FFN・Expert・Memory などのモジュール | core, tensor, graph, memory | 3 |
| `nexyra-router` | 経路選択・計算深度の決定 | core, neural | 6 |
| `nexyra-tokenizer` | 独自 BPE | core | 3 |
| `nexyra-lm` | backbone と LM head | core, tensor, neural, tokenizer | 3 |
| `nexyra-optimizer` | SGD・AdamW | core, tensor, autograd | 2 |

## 学習と推論

| クレート | 責務 | 依存 | 実装フェーズ |
| --- | --- | --- | --- |
| `nexyra-train` | 学習ループ・分散学習 | core, tensor, graph, neural, optimizer, checkpoint, collective | 3 |
| `nexyra-infer` | KV cache・batching・投機的デコード | core, tensor, graph, neural, router, lm, memory, tokenizer | 3 |
| `nexyra-api` | OpenAI 互換 API | core, infer, lm, tokenizer | 8 |

## 分散

| クレート | 責務 | 依存 | 実装フェーズ |
| --- | --- | --- | --- |
| `nexyra-mesh` | ノード管理・参加と離脱・トポロジ | core | 5 |
| `nexyra-protocol` | フレーム・シリアライズ・多重化 | core, mesh | 5 |
| `nexyra-collective` | AllReduce・AllGather・Broadcast | core, tensor, mesh, protocol | 5 |
| `nexyra-storage` | ローカル・分散ストレージ抽象 | core | 5 |
| `nexyra-checkpoint` | チェックポイント保存・復旧 | core, tensor, storage | 5 |
| `nexyra-scheduler` | 計算グラフのスケジューリング | core, graph | 5 |
| `nexyra-runtime` | 配置・障害検出・再スケジューリング | core, graph, scheduler, mesh, protocol, collective, checkpoint | 5 |

## バックエンド

GPU バックエンドは `unsafe` を許可し、OS・GPU ドライバ API の呼び出しを閉じ込めます。
外部 crate のバインディングは使わず、必要なシンボルは自前で宣言します。

| クレート | 対象 | 優先度 | 実装フェーズ |
| --- | --- | --- | --- |
| `nexyra-backend-cpu` | 汎用 CPU（スカラー / SIMD） | 1 | 1 |
| `nexyra-backend-vulkan` | Intel / AMD / NVIDIA | 2 | 4 |
| `nexyra-backend-cuda` | NVIDIA（Driver API） | 3 | 4 |
| `nexyra-backend-levelzero` | Intel | 4 | 7 |
| `nexyra-backend-hip` | AMD | 5 | 7 |

## ツール

| クレート | 責務 | 依存 | 実装フェーズ |
| --- | --- | --- | --- |
| `nexyra-cli` | CLI エントリポイント | core, api, train, infer, runtime | 3 |

## 追加時のルール

1. 既存クレートで責務を表現できないことを先に確認する
2. 依存は下位レイヤーにだけ張る（循環は ADR で扱う）
3. 外部 crate は追加しない（[0001](decisions/0001-no-external-deps.md)）
4. 追加したらこの表と `docs/architecture.md` の依存グラフを更新する
5. 骨格の間は `scripts/check-crate-layout.sh` が表と実際の構成を照合する
