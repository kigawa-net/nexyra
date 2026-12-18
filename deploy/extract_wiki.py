#!/usr/bin/env python3
"""日本語 Wikipedia ダンプをストリーミングで読み、日本語散文サンプルを抽出する。

データは CC BY-SA 4.0。dumps.wikimedia.org から取得し、
学習利用時は帰属表示すること (deploy/README.md 参照)。

使い方: curl -s <dump.bz2> | python3 extract_wiki.py --out /tmp/wiki-ja-sample.txt --target 2200000
ID ハッシュで均等サンプリングし、記事ブロック (300 文字以上) を集める。
"""
import argparse
import bz2
import hashlib
import html
import re
import sys

NS_SKIP = ("ファイル:", "画像:", "Image:", "File:", "カテゴリ:", "Category:",
           "テンプレート:", "Template:", "プロジェクト:", "ヘルプ:", "Portal:",
           "Wikipedia:", "ノート:", "利用者:", "メディア:", "特別:", "トーク:",
           "モジュール:", "Draft:", "TimedText:")


def clean_wiki(text: str) -> str:
    text = html.unescape(text)
    text = re.sub(r"<!--.*?-->", "\n", text, flags=re.S)
    text = re.sub(r"<ref[^>]*>.*?</ref>", " ", text, flags=re.S | re.I)
    text = re.sub(r"<ref[^>]*/>", " ", text, flags=re.I)
    text = re.sub(r"<references[^>]*>.*?</references>", " ", text, flags=re.S | re.I)
    # テーブル (入れ子に弱いので反復除去)
    for _ in range(6):
        new = re.sub(r"{\|(?:[^{}]|\{[^{}]+\})*?\|}", "\n", text, flags=re.S)
        if new == text:
            break
        text = new
    # テンプレート (反復除去)
    for _ in range(8):
        new = re.sub(r"{{(?:[^{}]|\{[^{}]+\})+?}}", " ", text, flags=re.S)
        if new == text:
            break
        text = new
    # 名前空間付きリンクは丸ごと除去
    text = re.sub(r"\[\[(?:" + "|".join(re.escape(n) for n in NS_SKIP) + r")[^\]]*\]\]", " ", text)
    text = re.sub(r"\[\[([^|\]]+)\|([^\]]+)\]\]", r"\2", text)
    text = re.sub(r"\[\[([^\]]+)\]\]", r"\1", text)
    text = re.sub(r"\[https?://[^\s\]]+\s+([^\]]+)\]", r"\1", text)
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"'''?", "", text)
    text = re.sub(r"^=+\s*(.*?)\s*=+$", r"\1", text, flags=re.M)
    text = re.sub(r"__[A-Z_]+__", " ", text)
    text = re.sub(r"</?(small|br|sup|sub|span|div|p|b|i|u|code|kbd|samp|var|math)[^>]*>", " ", text)
    text = text.replace("&amp;", "＆")
    text = re.sub(r"^[ \t]*[*:;#]+[ \t]+", "", text, flags=re.M)
    text = re.sub(r"[ \t]+", " ", text)
    return text


def jp_lines(text: str) -> list[str]:
    out = []
    for line in text.splitlines():
        line = line.strip()
        if len(line) < 16:
            continue
        if "{{" in line or "}}" in line:
            continue
        if re.match(r"\s*\|", line):
            continue
        if re.search(r"&(lt|gt|quot|nbsp|#\d+);", line):
            continue
        jp = len(re.findall(r"[\u3040-\u30ff\u4e00-\u9fff]", line))
        visible = len(re.sub(r"\s", "", line))
        if jp < 4 or visible == 0 or jp / visible < 0.15:
            continue
        out.append(line)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--target", type=int, default=2200000)
    ap.add_argument("--mod", type=int, default=600)
    ap.add_argument("--in", dest="inp", default=None,
                    help="入力 bz2 ファイル (省略時は stdin)")
    ap.add_argument("--invert", action="store_true",
                    help="hash %% mod == 0 以外を採用 (学習に使っていない裏側を検証用に抜く)")
    args = ap.parse_args()

    # bz2.open / BZ2File は multistream 連結にネイティブ対応する。
    # 自前の BZ2Decompressor 繋ぎ変えは境界処理が壊れやすいため使わない。
    if args.inp:
        inp = bz2.open(args.inp, "rb")
    else:
        inp = bz2.BZ2File(sys.stdin.buffer)
    buf = ""
    kept, used = [], 0
    pages = scanned = 0
    while True:
        raw = inp.read(1 << 20)
        if raw == b"":
            break
        buf += raw.decode("utf-8", errors="ignore")
        while True:
            s = buf.find("<page>")
            e = buf.find("</page>", s)
            if s < 0 or e < 0:
                buf = buf[s:] if s >= 0 else ""
                break
            page = buf[s:e + 7]
            buf = buf[e + 7:]
            scanned += 1
            if scanned % 100000 == 0:
                print(f"progress scanned={scanned} kept={len(kept)} chars={used}", file=sys.stderr, flush=True)
            m_ns = re.search(r"<ns>(\d+)</ns>", page)
            if not m_ns or m_ns.group(1) != "0":
                continue
            m_title = re.search(r"<title>(.*?)</title>", page, flags=re.S)
            m_text = re.search(r"<text[^>]*>(.*?)</text>", page, flags=re.S)
            if not m_title or not m_text:
                continue
            title = m_title.group(1)
            if title.startswith(tuple(NS_SKIP)) or "/" in title:
                continue
            text = m_text.group(1)
            if text.lstrip().upper().startswith("#REDIRECT") or text.lstrip().startswith("#転送"):
                continue
            pid = hashlib.md5(title.encode()).hexdigest()
            hit = int(pid, 16) % args.mod == 0
            if args.invert:
                hit = not hit
            if not hit:
                continue
            pages += 1
            lines = jp_lines(clean_wiki(text))
            block = f"# wiki/{title}\n\n" + "\n".join(lines) if lines else ""
            if sum(len(l) for l in lines) >= 300:
                if used + len(block) <= args.target:
                    kept.append(block)
                    used += len(block)
                if used >= args.target:
                    break
            # ブロックは最小 300 文字なので、残余が 300 未満なら今後 1 件も
            # 入らない。ナップサック停止による最後までの走査を防ぐ
            # (出力は変わらない。早期打ち止めで val 生成が数十秒で終わる)。
            if args.target - used < 300:
                break
        # ページループを抜けた後も外側の読み込みループを止める
        # (残余 < 300 なら今後 1 件も入らないので出力は変わらない)。
        if used >= args.target or args.target - used < 300:
            break
    inp.close()
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n\n---\n\n".join(kept))
    print(f"scanned={scanned} kept_articles={len(kept)} chars={used}", flush=True)


if __name__ == "__main__":
    main()
