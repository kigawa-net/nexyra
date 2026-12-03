# 0008 — GPU 台帳をプロトコル v2 で伝達する

- 状態: 採用
- 日付: 2026-12-03

## 背景

GPU の増減を実行中に扱うには、ノードが「どの GPU を、どの ID で、どれだけの VRAM で
持っているか」をクラスタに伝える必要があります。従来の `Capabilities` は GPU 名を
1 つ持つだけで、VRAM も複数 GPU も表現できませんでした。`runtime` のデバイス台帳は
手動で `set_devices` するしかなく、ノード参加時に自動では埋まりませんでした。

`NodeInfo` のペイロードは v1 で `last_seen_ms` を最後のフィールドとしており、
末尾に拡張領域がありません。GPU 一覧を追加するには形式を変える必要があります。

## 決定

- **`Capabilities` に `gpus: Vec<GpuInfo>` を追加する**。`GpuInfo` は
  `id`（ノード内で一意、0 は無効）、`name`（1..=64 バイト）、`memory_bytes`（VRAM、0 は不正）
  を持つ。最大 64 枚。
- **代表的な GPU 名 `gpu` は残す**。ノード単位のアフィニティと既存の `plan` が使う。
  `gpus` はデバイス単位の配置に使う。
- **`NodeInfo` のペイロード v2 で、`last_seen_ms` の後ろに GPU 一覧を追加する**。
  `u16` の枚数、各 GPU の `u64 id`、文字列の名前、`u64 memory_bytes` の順。
- **プロトコルバージョンを 2 に上げる**。v1 のフレームは v2 のノードでは拒否し、
  v2 のフレームは v1 のノードで拒否する。混在クラスタは許さず、接続時に明示的に失敗させる。
- **v2 のデコーダは v1 の `NodeInfo` も読める**。`last_seen_ms` の後ろにバイトが無ければ
  GPU 一覧は空として扱う。移行期間に古いペイロードを読むため。
- **`runtime::node_join` は `Capabilities::gpus` をデバイス台帳に変換する**。
  これでノード参加時に GPU が自動で載り、`replan_devices` がそのまま使える。
  再参加で構成が変わった場合は、呼び出し側が `replan_devices` を呼ぶ。
- **GPU の検証は `mesh` に寄せる**。ID の重複、0、名前の長さ、VRAM 0 を
  `Capabilities::validate` で拒否する。`protocol` は符号化前に同じ検証を通す。

## 帰結

- `nexyra-mesh`: `GpuInfo`、`Capabilities::gpus`、`MAX_GPUS`、検証（実装済み）。
- `nexyra-protocol`: `VERSION = 2`、`NodeInfo` の GPU 一覧の符号化・復号、
  v1 ペイロードの読み取り（実装済み）。
- `nexyra-runtime`: `node_join` が `gpus` を台帳へ変換（実装済み）。
- `nexyra-backend-vulkan`: `VulkanBackend::vram_bytes` と `detect_devices` で
  device-local ヒープから VRAM を自動検出する（実装済み）。
- `nexyra-backend-levelzero`: `LevelZero::memory_info` と
  `LevelZeroBackend::vram_bytes` でデバイスローカルメモリを検出する（実装済み）。
- `nexyra-backend-hip`: `Hip::memory_info` / `total_memory_bytes` で総メモリを検出する
  （実装済み）。
- `docs/protocol.md` を v2 に更新する。

## 検討した代替案

- **GPU 一覧を別メッセージ種別にする**: 未知の種別を拒否する現仕様では、
  機能ネゴシエーションを先に作る必要がある。まずはバージョンで区切る方が単純なため却下。
- **既存の `gpu` 文字列に JSON などを詰める**: 型が壊れ、検証も困難なため却下。
- **VRAM を送らず名前だけ増やす**: デバイス配置に必要な容量が分からないため却下。
- **バージョンを上げずに末尾拡張する**: v1 のノードが新しいペイロードを
  「trailing bytes」として拒否し、原因が分かりにくいため却下。
