# deploy

## コンテナイメージ

`Dockerfile` は `nexyra serve` と小さなデモモデル **Nexyra Kotova**（`nexyra-kotova`）を
含むイメージを作ります。モデルは `deploy/model/` に同梱した、利用許可が明確なデータのみで
学習した約 6.27M パラメータの Transformer です。**学習型の絶対位置エンコーディング**
（[max_seq_len, hidden] のテーブルをトークン埋め込みに加算）を持ちます。テーブルは
ゼロ初期化なので旧チェックポイントから warm-start できますが、**読み込み側も位置
テーブルを理解する新しいバイナリが必須**です（旧バイナリで読むと PE が無視される）。
内訳は kigawa-net の公開 README / docs（約 1.6M 文字、利用者自身の著作物）、
利用者自身の運用ログ（約 0.3M 文字）、日本語 Wikipedia 全量ダンプからのサンプル
（約 98.3M 文字、CC BY-SA 4.0、帰属表示あり）、青空文庫（約 14.6M 文字、CC-BY-4.0、
本文はパブリックドメイン。文語文体の偏りを避けるため wiki の 15% までに制限）で、
合計約 114.8M 文字です。AI アシスタントの出力は各社規約で
モデル学習への利用が禁じられているため使っていません。v10 コーパス（wiki 18.1M +
青空 2.7M）で学習したチェックポイントから位置エンコーディングをゼロ初期化で
warm-start し、v11 コーパス（wiki 1/15 サンプル 98.3M + 青空 14.6M）で
lr 0.00005 → 0.00003 → 0.00001 → 0.000005 の継続学習 20,000 steps に加え、
seed を変えながらさらに 16,000 steps（lr 0.00005 → 0.00001）を重ねました。
許可明確データのみの検証セット（未学習 wiki 記事 125 件・約 1.0M 文字、
`deploy/make_clean_val.sh` で再現可能）で検証損失 **4.02**、青空の未学習作品
119 件（約 1.0M 文字、作品ハッシュで分離）でも **4.21** です（v10 時点は 4.18 / 4.48。
位置エンコーディングの追加・コーパス拡充・seed ローテーションの両方が寄与）。
デモ用で、実用品質ではありません。メール・IP・UUID・パス・トークン等は
伏せていますが、内容の完全な除去は保証できません。
コーパスは `python3 deploy/build_clean_corpus.py` で再生成できます
（ローカルの公開リポジトリのチェックアウトと Wikipedia サンプルを読みます。
Wikipedia サンプルは `python3 deploy/extract_wiki.py --in <dump> --out ... --mod 120` で作ります。
青空文庫は `--aozora <jsonl.gz> --aozora-ratio 0.15` で 15% までに制限して混ぜ、
`--aozora-val-mod 8 --aozora-val-out <path>` で未学習の作品を検証用に分離します。
検証セットは `deploy/make_clean_val.sh <dump> <out>` で作ります）。

`--with-ai-logs` は旧方式のため残していますが、現行モデルでは使いません。

## 学習のバックエンド

`train` は `--backend cpu|vulkan`（既定は `NEXYRA_BACKEND` 環境変数、無ければ cpu）で
実行バックエンドを選べる。`vulkan` は `add` / `matmul`（順伝播・逆伝播とも）を GPU で
実行し、他の演算は CPU で行う混合実行。結果は CPU と同一（同一 seed で同一 loss）。

測定（Arc A750 / 20 コア CPU、負荷のある環境）:

| 構成 | CPU | Vulkan |
| --- | --- | --- |
| 6.27M（hidden 256 / 6 層 / batch 8） | 0.85 秒/step | 1.49 秒/step（GPU 転送の往復が支配的） |
| 28.3M（hidden 512 / 8 層 / batch 8） | 3.49 秒/step | 3.30 秒/step（CPU 使用時間は 5.8 分 → 3.6 分） |

小さいモデルでは CPU の方が速く、28M 以上では GPU が僅かに速く CPU 負荷も下がる。
GPU を速くするには演算間の中間テンソルを VRAM に保持する変更（現状は op ごとに
ホスト ⇄ デバイスを往復）が必要。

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
