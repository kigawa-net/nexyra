# deploy

## コンテナイメージ

`Dockerfile` は `nexyra serve` と小さなデモモデルを含むイメージを作ります。
モデルは `deploy/model/` に同梱した、kigawa-net の公開リポジトリの
README / docs（約 2.2M 文字）で学習した約 1.56M パラメータの Transformer です。
さらに `--with-ai-logs` で OpenCode の NOTES / chat-history を赤秘処理して
ファインチューニングしています（500 ステップ、lr 0.0003）。デモ用で、実用品質ではありません。
コーパスは `python3 deploy/collect_kigawa_corpus.py [--with-ai-logs]` で再生成できます
（ローカルの公開リポジトリのチェックアウトと AI ログを読みます）。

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

LiteLLM からは `nexyra` という completion モデルとして見えます
（`kigawa-net-k8s/litellm/configmap.yaml`）。`mode: completion` と
`api_base: http://nexyra-service.kigawa-net-nexyra.svc.cluster.local:80/v1`。

```bash
curl -s https://litellm.kigawa.net/v1/chat/completions \
  -H "Authorization: Bearer $LITELLM_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"nexyra","messages":[{"role":"user","content":"Nexyra is a small"}],"max_tokens":32}'
```
