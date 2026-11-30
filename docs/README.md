# ドキュメント

| ファイル | 内容 |
| --- | --- |
| [architecture.md](architecture.md) | レイヤー構成・依存グラフ・データフロー・分散設計 |
| [crates.md](crates.md) | クレートごとの責務・依存・実装フェーズ |
| [roadmap.md](roadmap.md) | フェーズ別の成果物と完了条件 |
| [protocol.md](protocol.md) | Nexyra Protocol のフレーム・メッセージ・認証（案） |
| [testing.md](testing.md) | 検証マトリクスと測定方法 |
| [decisions/](decisions/) | 設計判断の記録（ADR） |

## 読み方

1. まず [README](../README.md) で全体像をつかむ
2. [architecture.md](architecture.md) でレイヤーと依存を確認する
3. 触るクレートを [crates.md](crates.md) で確認する
4. 実装順は [roadmap.md](roadmap.md) に従う
5. 設計を変えるときは [decisions/](decisions/) に ADR を追加する

## ドキュメントの更新

- コードと設計が食い違ったら、同じ変更の中でドキュメントも直す
- 決定を変えたら ADR を追加し、古い ADR は「置き換え済み」と明記して残す
- 測定値は文書ではなく `benchmarks/` のレポートに残す
