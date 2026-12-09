# deploy

## コンテナイメージ

`Dockerfile` は `nexyra serve` と小さなデモモデル **Nexyra Kotova**（`nexyra-kotova`）を
含むイメージを作ります。モデルは `deploy/model/` に同梱した、利用許可が明確なデータのみで
学習した約 6.27M パラメータの Transformer です。内訳は kigawa-net の公開 README / docs（約 1.5M 文字。
利用者自身の著作物）、利用者自身の運用ログ（約 0.4M 文字）、日本語 Wikipedia 全量ダンプからの
サンプル（約 18.1M 文字、CC BY-SA 4.0、帰属表示あり）で、合計約 20.0M 文字です。AI アシスタントの出力は各社規約で
モデル学習への利用が禁じられているため使っていません。v7 コーパスで学習したチェックポイントから、
lr 0.00005 の継続学習を v8 コーパスで重ね（計 24,000 steps）、許可明確データのみの検証セット（未学習 wiki 記事
350KB）で検証損失 4.27 でした（AI 文体を含む旧検証セットとは尺度が異なるため単純比較できません）。
デモ用で、実用品質ではありません。メール・IP・UUID・パス・トークン等は
伏せていますが、内容の完全な除去は保証できません。
コーパスは `python3 deploy/build_clean_corpus.py` で再生成できます
（ローカルの公開リポジトリのチェックアウトと Wikipedia サンプルを読みます。
Wikipedia サンプルは `curl ダンプ | python3 deploy/extract_wiki.py` で作ります）。

`--with-ai-logs` は旧方式のため残していますが、現行モデルでは使いません。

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
