#!/bin/sh
# 許可明確データのみの検証セットを作る。
#
# 学習サンプル (extract_wiki.py 既定: md5(title) % mod == 0) と排他になるよう
# --invert で裏側の記事だけを拾う。同じダンプ・同じパラメータなら同じ内容に
# なるので、学習と検証の間でリークしない。
#
# 使い方:
#   deploy/make_clean_val.sh <jawiki-*-multistream.xml.bz2> <out.txt>
set -eu

dump=${1:?jawiki の multistream bz2 ダンプを指定}
out=${2:-/tmp/kigawa-clean-val.txt}
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)

python3 "$here/extract_wiki.py" --in "$dump" --out "$out" \
  --invert --mod 600 --target 1000000

# 同じダンプなら同じ検証セットになることを確認できるように記録する。
wc -c "$out"
sha256sum "$out" 2>/dev/null || true
