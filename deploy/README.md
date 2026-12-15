# deploy

## コンテナイメージ

`Dockerfile` は `nexyra serve` と小さなデモモデル **Nexyra Kotova**（`nexyra-kotova`）を
含むイメージを作ります。モデルは `deploy/model/` に同梱した、利用許可が明確なデータのみで
学習した約 6.27M パラメータの Transformer です。内訳は kigawa-net の公開 README / docs（約 1.6M 文字。
利用者自身の著作物）、利用者自身の運用ログ（約 0.5M 文字）、日本語 Wikipedia 全量ダンプからの
サンプル（約 18.1M 文字、CC BY-SA 4.0、帰属表示あり）、青空文庫（約 2.7M 文字、CC-BY-4.0、
本文はパブリックドメイン。文語文体の偏りを避けるため wiki の 15% までに制限）で、
合計約 22.9M 文字です。AI アシスタントの出力は各社規約で
モデル学習への利用が禁じられているため使っていません。v7 コーパスで学習したチェックポイントから、
v8 コーパス（wiki 全量）で 24,000 steps、v9 コーパス（青空 15% 混合）で 4,000 steps の
継続学習を重ね、許可明確データのみの検証セット（未学習 wiki 記事 125 件・約 1.0M 文字、
`deploy/make_clean_val.sh` で再現可能）で検証損失 4.20 でした。青空の未学習作品 119 件
（約 1.0M 文字、作品ハッシュで分離）でも 4.53 で、混合前の 4.88 から改善しています
（検証セットが旧版と異なるため過去の数値とは単純比較できません）。
デモ用で、実用品質ではありません。メール・IP・UUID・パス・トークン等は
伏せていますが、内容の完全な除去は保証できません。
コーパスは `python3 deploy/build_clean_corpus.py` で再生成できます
（ローカルの公開リポジトリのチェックアウトと Wikipedia サンプルを読みます。
Wikipedia サンプルは `python3 deploy/extract_wiki.py --in <dump> --out ... --mod 120` で作ります。
青空文庫は `--aozora <jsonl.gz> --aozora-ratio 0.15` で 15% までに制限して混ぜ、
`--aozora-val-mod 8 --aozora-val-out <path>` で未学習の作品を検証用に分離します。
検証セットは `deploy/make_clean_val.sh <dump> <out>` で作ります）。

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
