#!/usr/bin/env python3
"""利用許可が明確なデータのみでコーパスを構築する。

AI アシスタントの出力 (Claude/Codex/OpenCode 応答) は各社規約でモデル学習への
利用が禁じられているため含めない。自作 docs + 自分の NOTES + 日本語 Wikipedia
(CC BY-SA 4.0) + 青空文庫 (CC-BY-4.0、本文はパブリックドメイン) を使う。
青空文庫は文語文体のため `--aozora-ratio` で wiki に対する比率を絞り、
`--aozora-val-mod` で作品ハッシュにより検証用を分離できる。

汚れ対策 (v4 の監査で判明):
- .claude/worktrees や隠しディレクトリ配下の収穫を除外
- docs にも IP/UUID/パス等の赤秘を適用 (collect は email/token/hex のみだった)
- 表の区切り行を落とし、内容行の | を正規化 (削除ではなく温存)
- ライセンス定型文を除去
- 全ソース横断の行レベル重複除去 + ブロック類似除去
- 検証セット (val) に含まれる行を除外 (リーク防止)
- 清掃後に email/IPv4/URL が残った行は落とす (検証)
"""
import argparse
import hashlib
import random
import re
import sys
from pathlib import Path

PUBLIC = """.github kweb studilay-bot hakoniwa-core-plugin craft-tools server-chat keimvus RTPlugin hakate mc-manifest kest k8s-builders fomage keruta kigawa-net-k8s keruta-doc fonsole-doc keruta-agent krapition-doc keruta-admin keruta-api keruta-executor ktmut keruta-coder-template keruta-sdk kinfra linfra lp leafia kodel infra fonsole dilot kalender admin-panel lipl platform fortis exkes velink kivra recl mivra klestra qorynth vorelis baton nexyra""".split()
GROUPS = ["kigawa-net", "hal", "sakura", "san", "kigawa", "dele", "one", "pixelsia", "etc", "mksc", "cross", "intern", "grass-click"]
DEV = Path("/home/kigawa/dev")
DEFAULT_VAL = Path("/tmp/kigawa-expanded-val.txt")
DEFAULT_OUT = Path("/tmp/kigawa-v6-train.txt")

UUID = r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
LONG_ID = r"\b(?:[0-9a-fA-F]{32,}|[A-Za-z0-9_-]{32,})\b"
PATH_RE = r"(?<![\w])/(?:[\w.@+-]+/){1,}[\w.@+-]*"
TABLE_SEP = re.compile(r"^\|?[\s:\-|]*-{2,}[\s:\-|]*\|?\s*$")
LICENSE_RE = re.compile(r"(?i)license|copyright|spdx|apache-?2|mit license|all rights reserved|third_party|aosp_license")
LEAD_JUNK = re.compile(r"^(?:\$|>|\d{1,2}:\d{2}|\d{4}-\d{2}-\d{2}|[0-9a-f]{8,}\b|/[\w./-]+)")
VERIFY_RESIDUE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|\b\d{1,3}(?:\.\d{1,3}){3}\b|https?://\S+|\b(?:sk-|ghp_|gho_|github_pat_|xox[abp]-)[A-Za-z0-9_-]{8,}")


def redact(text: str) -> str:
    text = re.sub(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", "<email>", text)
    text = re.sub(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", "<ip>", text)
    text = re.sub(UUID, "<uuid>", text)
    text = re.sub(r"\b(?:sk-|ghp_|gho_|github_pat_|xox[abp]-)[A-Za-z0-9_-]{8,}", "<token>", text)
    text = re.sub(r"(?i)(bearer\s+)[A-Za-z0-9._~+/-]{8,}=*", r"\1<token>", text)
    text = re.sub(r"(?i)(password|passwd|secret|token|api[_-]?key)(\s*[:=]\s*)[^\s,;]{4,}", r"\1\2<redacted>", text)
    text = re.sub(LONG_ID, "<id>", text)
    text = re.sub(PATH_RE, "<path>", text)
    return text


def strip_markup(text: str) -> str:
    text = re.sub(r"```.*?```", "\n", text, flags=re.S)
    text = re.sub(r"`[^`\n]{1,120}`", " ", text)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\*\*|__", "", text)
    text = re.sub(r"^[ \t]*#{1,6}[ \t]*", "", text, flags=re.M)
    text = re.sub(r"^[ \t]*[-*+][ \t]+", "", text, flags=re.M)
    text = re.sub(r"[ \t]+", " ", text)
    return text


def norm_key(line: str) -> str:
    return re.sub(r"\s+", "", line)


def clean_lines(text: str, seen: set, min_len: int = 16) -> list[str]:
    text = strip_markup(text)
    text = redact(text)
    out = []
    for line in text.splitlines():
        line = line.strip()
        if len(line) < min_len:
            continue
        if TABLE_SEP.match(line):
            continue
        line = line.replace("|", " ")
        line = re.sub(r"\s+", " ", line).strip()
        if len(line) < min_len:
            continue
        if LICENSE_RE.search(line):
            continue
        if LEAD_JUNK.match(line):
            continue
        if VERIFY_RESIDUE.search(line):
            continue
        jp = len(re.findall(r"[\u3040-\u30ff\u4e00-\u9fff]", line))
        visible = len(re.sub(r"\s", "", line))
        if jp < 4 or visible == 0 or jp / visible < 0.15:
            continue
        key = norm_key(line)
        if key in seen:
            continue
        seen.add(key)
        out.append(line)
    return out


def harvest_docs() -> list[str]:
    found = {}
    for name in PUBLIC:
        for group in GROUPS:
            path = DEV / group / name
            if path.is_dir() and "-wt" not in name:
                found[name] = path
                break
    docs = []
    for name, repo in sorted(found.items()):
        files = []
        for pattern in ("README*", "docs/**/*.md", "docs/**/*.mdx", "docs/**/*.txt", "**/README.md", "**/README.txt", "*.md"):
            files.extend(repo.glob(pattern))
        for file in sorted(set(files)):
            if not file.is_file():
                continue
            rel = str(file.relative_to(repo))
            parts = rel.split("/")
            if any(p.startswith(".") for p in parts):
                continue
            if "worktree" in rel or "-wt" in rel:
                continue
            if any(part in rel for part in ("node_modules/", "target/", "vendor/", "dist/", "build/", ".next/", "LICENSE", "CHANGELOG")):
                continue
            try:
                text = file.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if not 80 <= len(text) <= 400_000:
                continue
            docs.append((f"{name}/{rel}", text))
    return docs


def notes_texts() -> list[str]:
    """利用者自身の運用ログのみ。chat-history は AI 応答を含むため使わない。"""
    notes = Path.home() / ".config/opencode/NOTES.md"
    if notes.exists():
        return [notes.read_text(encoding="utf-8")]
    return []


def wiki_texts(path: Path) -> list[str]:
    """deploy/extract_wiki.py の出力 (--- 区切り) を読む。"""
    if not path.exists():
        return []
    return [b for b in path.read_text(encoding="utf-8").split("\n\n---\n\n") if b.strip()]


def to_blocks(texts: list[str], seen: set, min_block: int = 200,
              dedupe_blocks: bool = True) -> list[str]:
    blocks = []
    for text in texts:
        lines = clean_lines(text, seen)
        if sum(len(l) for l in lines) >= min_block:
            blocks.append("\n".join(lines))
    if not dedupe_blocks:
        return blocks
    # ブロック類似除去 (Jaccard > 0.55)
    blocks.sort(key=len, reverse=True)
    kept, kept_sets = [], []
    for b in blocks:
        s = set(b.split("\n"))
        if any(len(s & k) / max(1, len(s | k)) > 0.55 for k in kept_sets):
            continue
        kept_sets.append(s)
        kept.append(b)
    return kept


def aozora_items(path: Path) -> list[tuple[int, str]]:
    """CC-BY-4.0 の青空文庫クリーニング済みデータ (jsonl.gz) を読む。
    本文はパブリックドメイン。帰属は deploy/README.md に記載。
    作品ID のハッシュと本文を返す (上流で重複除去済み)。"""
    import gzip
    import hashlib
    import json as _json

    if not path.exists() or path.stat().st_size == 0:
        return []
    picked: list[tuple[int, str]] = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                d = _json.loads(line)
            except ValueError:
                continue
            t = d.get("text") or ""
            if len(t) < 200:
                continue
            wid = str((d.get("meta") or {}).get("作品ID", t[:64]))
            h = int(hashlib.sha256(wid.encode()).hexdigest(), 16)
            picked.append((h, t))
    picked.sort(key=lambda x: x[0])
    return picked


def aozora_split(items: list[tuple[int, str]], val_mod: int,
                 max_books: int = 1500) -> tuple[list[str], list[str]]:
    """作品ハッシュで学習用と検証用に分ける。val_mod が 0 なら全部学習用。
    max_books は学習側のサンプル数上限 (ハッシュ順に均等間引き)。"""
    if val_mod <= 0:
        step = max(1, len(items) // max_books)
        return [t for _, t in items[::step][:max_books]], []
    train = [t for h, t in items if h % val_mod != 0]
    val = [t for h, t in items if h % val_mod == 0]
    step = max(1, len(train) // max_books)
    return train[::step][:max_books], val


def main(val_path: Path, out_path: Path, wiki_path: Path, aozora_path: Path | None,
         aozora_ratio: float = 0.0, aozora_val_mod: int = 0,
         aozora_val_out: Path | None = None, dedupe_wiki: bool = False,
         aozora_val_target: int = 1_000_000) -> None:
    val_text = val_path.read_text(encoding="utf-8")
    seen = {norm_key(l) for l in val_text.splitlines() if len(l.strip()) >= 16}
    print(f"val lines excluded: {len(seen)}")

    docs = harvest_docs()
    print(f"docs files: {len(docs)}")
    doc_blocks = to_blocks([t for _, t in docs], seen)
    print(f"docs blocks: {len(doc_blocks)} chars: {sum(len(b) for b in doc_blocks)}")

    notes_blocks = to_blocks(notes_texts(), seen)
    print(f"notes blocks: {len(notes_blocks)} chars: {sum(len(b) for b in notes_blocks)}")

    # wiki は記事単位で一意なので、既定では重いブロック類似除去を行わない。
    wiki_blocks = to_blocks(wiki_texts(wiki_path), seen, dedupe_blocks=dedupe_wiki)
    print(f"wiki blocks: {len(wiki_blocks)} chars: {sum(len(b) for b in wiki_blocks)}")

    aozora_blocks: list[str] = []
    if aozora_path is not None:
        train_texts, val_texts = aozora_split(aozora_items(aozora_path), aozora_val_mod)
        print(f"aozora split: train {len(train_texts)} / val {len(val_texts)} books")
        if aozora_val_out is not None and val_texts:
            # 検証セット自体に seen を適用しない (行の欠落を防ぐ)。
            val_blocks = to_blocks(val_texts, set(), dedupe_blocks=False)
            if aozora_val_target > 0:
                capped, acc = [], 0
                for b in val_blocks:
                    if acc + len(b) > aozora_val_target:
                        continue
                    capped.append(b)
                    acc += len(b)
                val_blocks = capped
            aozora_val_out.write_text("\n\n---\n\n".join(val_blocks), encoding="utf-8")
            print(f"aozora val blocks: {len(val_blocks)} chars: "
                  f"{sum(len(b) for b in val_blocks)} -> {aozora_val_out}")
        # 上流で重複除去済みのためブロック類似除去は省く (O(n^2) 回避)。
        got = to_blocks(train_texts, seen, dedupe_blocks=False)
        print(f"aozora blocks (raw): {len(got)} chars: {sum(len(b) for b in got)}")
        if aozora_ratio > 0:
            # 文体ドリフトを避けるため、wiki 文字数に対する比率で上限を切る。
            budget = int(aozora_ratio * sum(len(b) for b in wiki_blocks))
            picked, used = [], 0
            for b in got:
                if used + len(b) > budget:
                    break
                picked.append(b)
                used += len(b)
            aozora_blocks = picked
            print(f"aozora ratio cap {aozora_ratio:.2f}: budget {budget} chars")
        else:
            aozora_blocks = got
        print(f"aozora blocks: {len(aozora_blocks)} chars: {sum(len(b) for b in aozora_blocks)}")

    train = doc_blocks + notes_blocks + wiki_blocks + aozora_blocks
    rng = random.Random(7)
    rng.shuffle(train)
    out_path.write_text("\n\n---\n\n".join(train), encoding="utf-8")
    tc = sum(len(b) for b in train)
    print(f"TOTAL blocks: {len(train)} chars: {tc}")
    print("sources: own docs + own NOTES + jawiki (CC BY-SA 4.0)" +
          (" + aozora (CC-BY-4.0, PD texts)" if aozora_blocks else "") +
          "; AI outputs: none")
    # 残留チェック
    residue = VERIFY_RESIDUE.findall("\n".join(train))
    print(f"residue matches: {len(residue)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--val", default=str(DEFAULT_VAL))
    parser.add_argument("--wiki", default="/tmp/wiki-ja-sample.txt")
    parser.add_argument("--aozora", default=None)
    parser.add_argument("--aozora-ratio", type=float, default=0.0,
                        help="青空文庫の文字数を wiki 文字数のこの比率までに制限する (0 で無制限)")
    parser.add_argument("--aozora-val-mod", type=int, default=0,
                        help="作品ハッシュ %% N == 0 を検証用に分離する (0 で分離しない)")
    parser.add_argument("--aozora-val-out", default=None,
                        help="分離した青空文庫の検証セットの書き出し先")
    parser.add_argument("--aozora-val-target", type=int, default=1_000_000,
                        help="青空文庫の検証セットの目標文字数 (0 で無制限)")
    parser.add_argument("--dedupe-wiki", action="store_true",
                        help="wiki ブロックにも類似除去をかける (既定 off。記事単位で一意なので不要)")
    args = parser.parse_args()
    main(Path(args.val), Path(args.out), Path(args.wiki),
         Path(args.aozora) if args.aozora else None, args.aozora_ratio,
         args.aozora_val_mod,
         Path(args.aozora_val_out) if args.aozora_val_out else None,
         args.dedupe_wiki, args.aozora_val_target)
