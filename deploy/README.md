# deploy

## コンテナイメージ

`Dockerfile` は `nexyra serve` と小さなデモモデルを含むイメージを作ります。
モデルは `deploy/corpus.txt`（シェイクスピア、パブリックドメイン）で 2000 ステップ
学習した約 50 万パラメータの Transformer です。デモ用で、実用品質ではありません。

```bash
docker build -t harbor.kigawa.net/private/nexyra:main-<sha> .
docker push harbor.kigawa.net/private/nexyra:main-<sha>
```

ビルド時にデモモデルを学習するため、CPU で数分かかります。

## Kubernetes

マニフェストは `kigawa-net/kigawa-net-k8s` の `nexyra/` と `apps/nexyra-app.yml`。
ArgoCD アプリ `kigawa-net-nexyra-app` が namespace `kigawa-net-nexyra` に
Deployment / Service を作ります。イメージを更新するときは Deployment の
`image` タグを変えて main に反映します。

LiteLLM からは `nexyra` という completion モデルとして見えます
（`kigawa-net-k8s/litellm/configmap.yaml`）。`mode: completion` と
`api_base: http://nexyra-service.kigawa-net-nexyra.svc.cluster.local:80/v1`。

```bash
curl -s https://litellm.kigawa.net/v1/chat/completions \
  -H "Authorization: Bearer $LITELLM_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"nexyra","messages":[{"role":"user","content":"Nexyra is a small"}],"max_tokens":32}'
```
