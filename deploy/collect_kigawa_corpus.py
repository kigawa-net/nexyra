#!/usr/bin/env python3
"""kigawa-net の公開リポジトリの README / docs から学習コーパスを作る。

ローカルのチェックアウト（`/home/kigawa/dev/<group>/<repo>`）を読み、
コードブロック・URL・画像・HTML を落として 1 つのテキストにまとめる。
worktree や `target` / `node_modules` は除外する。

使い方:
    python3 deploy/collect_kigawa_corpus.py > /tmp/kigawa-corpus.txt
"""
import hashlib
import re
from pathlib import Path

# github.com/kigawa-net の public リポジトリ（2026-12 時点）
PUBLIC = """.github kweb studilay-bot hakoniwa-core-plugin craft-tools server-chat keimvus RTPlugin hakate mc-manifest kest k8s-builders fomage keruta kigawa-net-k8s keruta-doc fonsole-doc keruta-agent krapition-doc keruta-admin keruta-api keruta-executor ktmut keruta-coder-template keruta-sdk kinfra linfra lp leafia kodel infra fonsole dilot kalender admin-panel lipl platform fortis exkes velink kivra recl mivra klestra qorynth vorelis baton nexyra""".split()

GROUPS = ["kigawa-net", "hal", "sakura", "san", "kigawa", "dele", "one", "pixelsia", "etc", "mksc", "cross", "intern", "grass-click"]


def main() -> None:
    root = Path("/home/kigawa/dev")
    found = {}
    for name in PUBLIC:
        for group in GROUPS:
            path = root / group / name
            if path.is_dir() and "-wt" not in name:
                found[name] = path
                break
    seen = set()
    docs = []
    for name, repo in sorted(found.items()):
        files = []
        for pattern in ("README*", "docs/**/*.md", "docs/**/*.mdx", "docs/**/*.txt", "**/README.md", "**/README.txt", "*.md"):
            files.extend(repo.glob(pattern))
        for file in sorted(set(files)):
            if not file.is_file():
                continue
            rel = str(file.relative_to(repo))
            if any(part in rel for part in (".git/", "node_modules/", "target/", "vendor/", "dist/", "build/", ".next/", "LICENSE", "CHANGELOG")):
                continue
            try:
                text = file.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if not 80 <= len(text) <= 400_000:
                continue
            text = re.sub(r"```.*?```", "\n", text, flags=re.S)
            text = re.sub(r"`[^`\n]{1,80}`", " ", text)
            text = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", text)
            text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
            text = re.sub(r"https?://\S+", " ", text)
            text = re.sub(r"<[^>]+>", " ", text)
            text = re.sub(r"^\s*[-*|>#]+\s*", "", text, flags=re.M)
            text = re.sub(r"[ \t]+", " ", text)
            text = re.sub(r"\n{3,}", "\n\n", text).strip()
            if len(text) < 120:
                continue
            digest = hashlib.sha256(text.encode()).hexdigest()
            if digest in seen:
                continue
            seen.add(digest)
            docs.append(f"# {name}/{rel}\n\n{text}")
    print("\n\n---\n\n".join(docs), end="")


if __name__ == "__main__":
    main()
