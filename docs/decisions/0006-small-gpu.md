# 0006 — 小さい GPU を一級市民にする

- 状態: 採用
- 日付: 2026-12-03

## 背景

Nexyra の現在の実行経路は、GPU があることを前提にしつつも、実際には `CpuBackend` 固定で
動いています。GPU を使う場合も、次の前提が暗黙にあります。

- 1 台の GPU にモデル全体が収まる
- GPU の VRAM を配置判断に使える
- 量子化は CPU の推論だけで、GPU カーネルには適用しない
- OOM は異常終了として扱う

しかし、家庭用の 4〜8 GB GPU、integrated GPU、CPU だけのノードが混在する環境では、
この前提は成り立ちません。Nexyra は分散を前提とする以上、小さい GPU も計算資源として
使える必要があります。

## 決定

- **最小対応デバイスを設計目標にする**。4〜8 GB の GPU、integrated GPU、CPU だけの
  ノードで動くことを前提にする。
- **デバイス単位のメモリ配置**を行う。モジュールが GPU の VRAM に収まれば GPU、
  収まらなければ同じノードの CPU、それも無理なら他ノードへ置く。
- **1 台のデバイスにモデル全体が収まることを要求しない**。Pipeline / Module 並列で
  分割し、各デバイスは担当分だけを持つ。
- **量子化をメモリ削減の第一手段にする**。重みは INT8 / INT4、活性は必要に応じて
  INT8。GPU カーネルにも同じ量子化を適用する。
- **KV cache を予算管理する**。系列ごとの上限、ブロック確保、完了時の解放、
  必要なら縮小・退避を行う。
- **OOM を回復可能な状態として扱う**。バッチサイズ・KV cache・配置を縮小して再試行し、
  プロセスを落とさない。
- **Vulkan を移植性の基準にする**。integrated / discrete を問わず動く Vulkan を先に整え、
  Level Zero / HIP / CUDA は追加の高速化として扱う。CPU フォールバックは常に残す。
- 学習は、小さい GPU では勾配蓄積・活性チェックポイント・optimizer 状態のオフロードで
  メモリを抑える。収まらない場合はデータ並列の小さいバッチ参加者として扱う。

## 帰結

- `nexyra-scheduler` に `DeviceCapacity` / `DevicePlacement` / `plan_devices` を追加する
  （実装済み）。GPU に収まるモジュールを優先し、収まらない分を CPU に逃がす。
- `nexyra-mesh` の `Capabilities` に GPU の VRAM と種類を追加する（実装済み）。
  `protocol` v2 で伝達する（[0008](0008-gpu-protocol.md)）。
- `nexyra-protocol` の NodeInfo を拡張する（v2。実装済み）。
- `nexyra-runtime` の再配置をデバイス単位に広げる（実装済み）。GPU の増減は
  [0007](0007-hot-gpu.md) に分けて扱う。
- `nexyra-backend-vulkan` / `levelzero` / `hip` が VRAM 予算を公開する（実装済み。
  Vulkan は `vram_bytes` / `detect_devices`、Level Zero は `memory_info`、
  HIP は `memory_info` / `total_memory_bytes`）。
- `nexyra-tensor` の INT8 / INT4 を GPU カーネルへ展開する（未実装）。
- `benchmarks/` に「4 GB GPU で動く最大モデル」「OOM からの縮小再試行」を追加する。

## 検討した代替案

- **24 GB 以上の GPU を必須にする**: 分散を前提とする方針に反し、利用できる環境を
  狭めるため却下。
- **CPU だけで動かす**: 小さい GPU を遊ばせ、スループットの目標に届かないため却下。
- **Tensor Parallel を最初に実装する**: 小さい GPU では通信量が相対的に重く、
  Module / Pipeline 分割より先にやる理由がないため却下。
- **OOM 時にプロセスを終了する**: 長時間の学習・推論を落とすため却下。
