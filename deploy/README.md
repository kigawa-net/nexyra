# deploy

## コンテナイメージ

`Dockerfile` は `nexyra serve` と小さなデモモデル **Nexyra Kotova**（`nexyra-kotova`）を
含むイメージを作ります。モデルは `deploy/model/` に同梱した、kigawa-net の公開 README / docs（約 2.0M 文字）と、
OpenCode のセッションノート / チャット履歴を赤秘・整形して混ぜた AI ログ（約 0.36M 文字、
全体の 15%）で学習した約 6.27M パラメータの Transformer です。2,500 ステップ
（cosine + warmup、grad clip）で学習し、docs の検証損失は 4.33 でした。
デモ用で、実用品質ではありません。AI ログはメール・IP・トークン等を伏せていますが、
内容の完全な除去は保証できません。
コーパスは `python3 deploy/collect_kigawa_corpus.py` で再生成できます
（ローカルの公開リポジトリのチェックアウトを読みます）。

`--with-ai-logs` で OpenCode の NOTES / chat-history も赤秘・行フィルタ・重複除去して
混ぜられます。このモデルでは docs の約 18%（全体の約 15%）を使っています。
コードブロック・URL・コマンド・表・英語主体の行は落とし、日本語の散文だけを残しています。
再生成は `python3 deploy/mix_ai_logs.py --docs <docs コーパス> --out <出力>` です。

```bash
docker build -t harbor.kigawa.net/private/nexyra:main-<sha> .
docker push harbor.kigawa.net/private/nexyra:main-<sha>
```

## Kubernetes

マニフェストは `kigawa-net/kigawa-net-k8s` の `nexyra/` と `apps/nexyra-app.yml`。
ArgoCD アプリ `kigawa-net-nexyra-app` が namespace `kigawa-net-nexyra` に
Deployment / Service を作ります。モデルは initContainer が GitHub の
`deploy/model/`（コミット固定 URL）から `/models/nexyra` へダウンロードするため、
モデルだけを差し替えるときはイメージを作り直さずに URL のコミットを変えられます。

LiteLLM からは `nexyra-kotova` という completion モデルとして見えます
（`kigawa-net-k8s/litellm/configmap.yaml`）。`mode: completion` と
`api_base: http://nexyra-service.kigawa-net-nexyra.svc.cluster.local:80/v1`。

```bash
curl -s https://litellm.kigawa.net/v1/chat/completions \
  -H "Authorization: Bearer $LITELLM_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"nexyra-kotova","messages":[{"role":"user","content":"Nexyra is a small"}],"max_tokens":32}'
```
