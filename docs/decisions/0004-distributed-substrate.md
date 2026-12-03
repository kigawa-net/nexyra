# 0004 — 分散基盤を横断レイヤーとして扱う

- 状態: 採用
- 日付: 2026-12-03

## 背景

当初の設計では、分散系のクレート（`mesh` / `protocol` / `collective` / `storage` /
`checkpoint` / `scheduler` / `runtime`）をまとめて L6 に置いていました。
しかし実装が進むと、次の依存が生まれました。

- `nexyra-router`（モデル層）→ `nexyra-protocol`（L6）
- `nexyra-train`（実行層）→ `nexyra-collective` / `nexyra-checkpoint`（L6）
- `nexyra-cli`（インターフェース層）→ `nexyra-runtime`（L6）

このままでは「依存は常に下位レイヤーへ」という原則と、L6 が L3〜L5 より上にある
という番号付けが矛盾します。また、分散系クレートの依存先も一様ではありません。

- `mesh` は core のみ
- `protocol` は `mesh`
- `collective` は `tensor` と `protocol`
- `checkpoint` は `tensor` と `storage`
- `scheduler` は `graph`
- `runtime` は `scheduler` / `mesh` / `protocol` / `collective` / `checkpoint`

## 決定

- 分散系クレートに単一のレイヤー番号を振らない。
- 抽象度の層（core → platform → tensor/graph → model → execution → interface）とは別に、
  「分散基盤」という横断クレート群として扱う。
- 各クレートの位置は、依存先の深さと利用する層で説明する。
- 横断クレートから上位層への依存は禁止する。今回見つかった `nexyra-router` →
  `nexyra-protocol` は例外として許容せず、`TcpTokenLink` をモデル層から分離する
  設計負債として記録する。
- `nexyra-cli` は合成ルートとして、バックエンドや `storage` を直接組み立ててよい。

## 帰結

- `docs/architecture.md` のレイヤー図から L6 を外し、分散基盤を横断クレートとして示す。
- 依存グラフは `Cargo.toml` の直接依存と一致させる。
- 新しい分散クレートを追加するときは、層番号ではなく「何に依存し、誰が使うか」で
  位置づける。
- `nexyra-router` の TCP 実装は、別クレート（`nexyra-collective` など）へ移す。

## 検討した代替案

- 分散系を L6 のまま維持し、上位層からの依存を例外として列挙する:
  例外が増えるたびに説明が必要になり、依存検査もできないため却下。
- 分散系をすべて L1 に下げる: `runtime` が `graph` に依存するため、実際の依存より
  下には置けないため却下。
- `router` の TCP 実装をそのまま許容する: モデル層がトランスポートを持ち、
  テスト時にネットワークが必須になるため却下。
