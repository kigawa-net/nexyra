#!/usr/bin/env python3
"""v5 クリーンコーパスを構築する。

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
import json
import random
import re
import sys
from pathlib import Path

PUBLIC = """.github kweb studilay-bot hakoniwa-core-plugin craft-tools server-chat keimvus RTPlugin hakate mc-manifest kest k8s-builders fomage keruta kigawa-net-k8s keruta-doc fonsole-doc keruta-agent krapition-doc keruta-admin keruta-api keruta-executor ktmut keruta-coder-template keruta-sdk kinfra linfra lp leafia kodel infra fonsole dilot kalender admin-panel lipl platform fortis exkes velink kivra recl mivra klestra qorynth vorelis baton nexyra""".split()
GROUPS = ["kigawa-net", "hal", "sakura", "san", "kigawa", "dele", "one", "pixelsia", "etc", "mksc", "cross", "intern", "grass-click"]
DEV = Path("/home/kigawa/dev")
DEFAULT_VAL = Path("/tmp/kigawa-expanded-val.txt")
DEFAULT_OUT = Path("/tmp/kigawa-v5-train.txt")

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


def claude_texts() -> list[str]:
    root = Path.home() / ".claude/projects"
    out = []
    for file in sorted(root.glob("**/*.jsonl")):
        try:
            handle = file.open("r", encoding="utf-8", errors="ignore")
        except OSError:
            continue
        with handle:
            for line in handle:
                if '"assistant"' not in line:
                    continue
                try:
                    data = json.loads(line)
                except Exception:
                    continue
                msg = data.get("message") or {}
                if msg.get("role") != "assistant":
                    continue
                texts = [b.get("text") or "" for b in msg.get("content") or []
                         if isinstance(b, dict) and b.get("type") == "text"]
                text = "\n".join(t for t in texts if t)
                if len(text) >= 80:
                    out.append(text)
    return out


def codex_texts() -> list[str]:
    out = []
    files = []
    for f in sorted((Path.home() / ".codex/sessions").rglob("rollout-*.jsonl")):
        files.append(f)
    for f in sorted((Path.home() / ".codex/archived_sessions").glob("rollout-*.jsonl")):
        if f not in files:
            files.append(f)
    for file in files:
        try:
            handle = file.open("r", encoding="utf-8", errors="ignore")
        except OSError:
            continue
        with handle:
            for line in handle:
                if "assistant" not in line:
                    continue
                try:
                    data = json.loads(line)
                except Exception:
                    continue
                p = data.get("payload")
                if not isinstance(p, dict) or p.get("role") != "assistant":
                    continue
                for b in p.get("content") or []:
                    if isinstance(b, dict) and b.get("type") == "output_text" and b.get("text"):
                        if len(b["text"]) >= 80:
                            out.append(b["text"])
    return out


def opencode_texts() -> list[str]:
    notes = Path.home() / ".config/opencode/NOTES.md"
    chat_dir = Path.home() / ".local/share/opencode/chat-history"
    srcs = []
    if notes.exists():
        srcs.append(notes.read_text(encoding="utf-8"))
    for file in sorted(chat_dir.glob("*.md")):
        try:
            t = file.read_text(encoding="utf-8")
        except OSError:
            continue
        if len(t) >= 80:
            srcs.append(t)
    return srcs


def to_blocks(texts: list[str], seen: set, min_block: int = 200) -> list[str]:
    blocks = []
    for text in texts:
        lines = clean_lines(text, seen)
        if sum(len(l) for l in lines) >= min_block:
            blocks.append("\n".join(lines))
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


def main(val_path: Path, out_path: Path) -> None:
    val_text = val_path.read_text(encoding="utf-8")
    seen = {norm_key(l) for l in val_text.splitlines() if len(l.strip()) >= 16}
    print(f"val lines excluded: {len(seen)}")

    docs = harvest_docs()
    print(f"docs files: {len(docs)}")
    doc_blocks = to_blocks([t for _, t in docs], seen)
    print(f"docs blocks: {len(doc_blocks)} chars: {sum(len(b) for b in doc_blocks)}")

    claude_blocks = to_blocks(claude_texts(), seen)
    print(f"claude blocks: {len(claude_blocks)} chars: {sum(len(b) for b in claude_blocks)}")

    codex_blocks = to_blocks(codex_texts(), seen)
    print(f"codex blocks: {len(codex_blocks)} chars: {sum(len(b) for b in codex_blocks)}")

    opencode_blocks = to_blocks(opencode_texts(), seen)
    print(f"opencode blocks: {len(opencode_blocks)} chars: {sum(len(b) for b in opencode_blocks)}")

    train = doc_blocks + claude_blocks + codex_blocks + opencode_blocks
    rng = random.Random(7)
    rng.shuffle(train)
    out_path.write_text("\n\n---\n\n".join(train), encoding="utf-8")
    tc = sum(len(b) for b in train)
    dc = sum(len(b) for b in doc_blocks)
    print(f"TOTAL blocks: {len(train)} chars: {tc} (docs {dc} / AI {tc - dc}, AI {100 * (tc - dc) / tc:.1f}%)")
    # 残留チェック
    residue = VERIFY_RESIDUE.findall("\n".join(train))
    print(f"residue matches: {len(residue)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--val", default=str(DEFAULT_VAL))
    args = parser.parse_args()
    main(Path(args.val), Path(args.out))
