# models

モデル定義・設定・重みの配置ルールを置きます。重みそのものはリポジトリに含めません。

```text
models/
├── nexyra-lm-v0.toml     初期プロトタイプの設定
└── README.md
```

設定ファイルには少なくとも次を書きます。

- hidden size / layers / heads
- context length
- Expert 数と routing（Top-k）
- dtype と量子化
- トークナイザの語彙サイズ

重みは `models/weights/`（`.gitignore` 対象）か外部ストレージに置き、
チェックポイントの形式は `nexyra-checkpoint` の仕様に従います。

## 配信中のデモモデル

**Nexyra Kotova**（`nexyra-kotova`）は、kigawa-net の公開 README / docs で学習した
約 6.27M パラメータのデモモデルです。公開 docs に加えて、赤秘・整形した AI ログ
（OpenCode + Claude + Codex）を約 55% 混ぜています。重みとトークナイザは `deploy/model/` に置き、
Kubernetes では initContainer が GitHub から取得します。API のモデル ID も
`nexyra-kotova` です。
