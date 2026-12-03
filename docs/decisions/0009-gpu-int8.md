# 0009 — GPU の INT8 行列積を i32 累積で実装する

- 状態: 採用
- 日付: 2026-12-03

## 背景

量子化推論は CPU で INT8 / INT4 が動いていますが、GPU カーネルは f32 だけでした。
小さい GPU でメモリを抑えるには、重みと活性を整数のまま積和し、最後にスケールを
掛ける経路が必要です。一方で、8 ビットの storage buffer は Vulkan の拡張
（`storageBuffer8BitAccess`）を要求し、全てのデバイスで使えるとは限りません。

## 決定

- **Vulkan に INT8 行列積 `matmul_i8` を追加する**。i8 × i8 を i32 に累積し、
  `Vec<i32>` を返す。スケールは掛けない（呼び出し側で適用する）。
- **i8 は 4 バイトずつ u32 にパックして転送する**。シェーダ内でシフトとマスクで
  1 バイトを取り出し、符号拡張する。8 ビット storage buffer の拡張を要求しない。
- **1 スレッドが 1 出力を担当する素朴なカーネルから始める**。正しさを先に固定し、
  スループットは後で最適化する。現在は 16×16 の共有メモリタイル版
  （`matmul_i8_i32_tiled` / `matmul_i4_i32_tiled`）を既定に置き換えた。
- **整数の累積は i32**。i8 × i8 の和が i32 を超える規模は想定しない。
- **スケールは呼び出し側の責務**。行ごとの活性スケール（`QuantizedRows`）と
  重みスケールを CPU 側で掛ければ、既存の量子化 API と組み合わせられる。
- INT4 は同じ枠組みで、1 バイトに 2 値を詰めて取り出す。今回 INT8 と INT4 の両方を
  実装する（INT4 は重みのみ。活性は INT8）。

## 帰結

- `nexyra-kernel`: `matmul_i8_i32` / `matmul_i4_i32`（素朴版）と
  `matmul_i8_i32_tiled` / `matmul_i4_i32_tiled`（16×16 共有メモリタイル）の SPIR-V、
  整数型・シフト・除算・ビットキャストのビルダー API（実装済み）。
- `nexyra-backend-vulkan`: `VulkanBackend::matmul_i8` / `matmul_i4` / `matmul_i4_packed`
  はタイル版を既定で使う（実装済み）。CPU 参照実装との一致テストを、列数がパック境界の
  倍数でない形や 0 次元も含めて追加した。
- `nexyra-compute` の `QuantizedMatmul` と `CpuQuantizedMatmul`、それを実装した
  `CpuBackend` / `VulkanBackend`（実装済み）。`QuantizedLinear::forward_with` と
  `QuantizedTransformerLm::forward_with` から GPU を使える。
- `int_matmul_bench` で Arc A750 の 512³ が約 4.0〜7.5 ms → 約 1.5〜1.9 ms、
  1024³ が約 17〜33 ms → 約 10〜13 ms（ホスト転送込み）。
- 未実装: Level Zero / HIP の INT8 / INT4。
- `benchmarks/` に INT8 と f32 のスループット・VRAM 比較を追加する。

## 検討した代替案

- **8 ビット storage buffer をそのまま使う**: `storageBuffer8BitAccess` 非対応の
  デバイスで動かないため却下。
- **f32 に戻してから積和する**: メモリ削減にも速度にもつながらないため却下。
- **最初から 32×32 タイルで実装する**: 整数カーネルの正しさを先に固定したいため、
  素朴な版を先に採用。
- **カーネル内でスケールまで掛ける**: 行ごとの活性スケールを渡す配列が増え、
  既存の量子化 API との対応も複雑になるため、呼び出し側に任せる。
