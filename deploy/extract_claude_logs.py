#!/usr/bin/env python3
"""Claude のセッションログから、学習用の日本語散文を抽出する。

`~/.claude/projects/**/*.jsonl` の assistant / user メッセージから text ブロックだけを読み、
コードブロック・URL・パス・UUID・トークン等を落として 1 つのテキストにする。
`--role` で assistant（既定）/ user / both を選ぶ。出力は `---` 区切りのブロック。
user には指示文が多く、assistant より短く口語的になる。

使い方:
    python3 deploy/extract_claude_logs.py --out /tmp/claude-clean.txt
    python3 deploy/extract_claude_logs.py --role user --out /tmp/claude-user-clean.txt
    python3 deploy/extract_claude_logs.py --role both --out /tmp/claude-both-clean.txt
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

ROOT = Path.home() / ".claude/projects"

UUID = r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
LONG_ID = r"\b(?:[0-9a-fA-F]{32,}|[A-Za-z0-9_-]{32,})\b"
PATH = r"(?<![\w])/(?:[\w.@+-]+/){1,}[\w.@+-]*"


def redact(text: str) -> str:
    text = re.sub(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", "<email>", text)
    text = re.sub(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", "<ip>", text)
    text = re.sub(UUID, "<uuid>", text)
    text = re.sub(r"\b(?:sk-|ghp_|gho_|github_pat_|xox[abp]-)[A-Za-z0-9_-]{8,}", "<token>", text)
    text = re.sub(r"(?i)(bearer\s+)[A-Za-z0-9._~+/-]{8,}=*", r"\1<token>", text)
    text = re.sub(r"(?i)(password|passwd|secret|token|api[_-]?key)(\s*[:=]\s*)[^\s,;]{4,}", r"\1\2<redacted>", text)
    text = re.sub(LONG_ID, "<id>", text)
    text = re.sub(PATH, "<path>", text)
    return text


def clean_lines(text: str) -> list[str]:
    text = re.sub(r"```.*?```", "\n", text, flags=re.S)
    text = re.sub(r"`[^`\n]{1,120}`", " ", text)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"\*\*|__", "", text)
    text = re.sub(r"^[ \t]*#{1,6}[ \t]*", "", text, flags=re.M)
    text = re.sub(r"^[ \t]*[-*+][ \t]+", "", text, flags=re.M)
    text = redact(text)
    out, seen = [], set()
    for line in text.splitlines():
        line = line.strip()
        if len(line) < 20 or line.count("|") >= 3:
            continue
        if re.match(r"^(?:\$|>|\d{1,2}:\d{2}|\d{4}-\d{2}-\d{2})", line):
            continue
        jp = len(re.findall(r"[\u3040-\u30ff\u4e00-\u9fff]", line))
        visible = len(re.sub(r"\s", "", line))
        if jp < 6 or visible == 0 or jp / visible < 0.2:
            continue
        key = re.sub(r"\s+", "", line)
        if key in seen:
            continue
        seen.add(key)
        out.append(line)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--role", choices=["assistant", "user", "both"], default="assistant")
    args = parser.parse_args()

    blocks, global_lines = [], set()
    for file in sorted(ROOT.glob("**/*.jsonl")):
        try:
            handle = file.open("r", encoding="utf-8", errors="ignore")
        except OSError:
            continue
        with handle:
            for line in handle:
                if '"assistant"' not in line and '"user"' not in line:
                    continue
                try:
                    data = json.loads(line)
                except Exception:
                    continue
                message = data.get("message") or {}
                role = message.get("role")
                if args.role == "both":
                    if role not in ("assistant", "user"):
                        continue
                elif role != args.role:
                    continue
                texts = [
                    block.get("text") or ""
                    for block in message.get("content") or []
                    if isinstance(block, dict) and block.get("type") == "text"
                ]
                text = "\n".join(t for t in texts if t)
                if len(text) < 80:
                    continue
                lines = []
                for cleaned in clean_lines(text):
                    key = re.sub(r"\s+", "", cleaned)
                    if key in global_lines:
                        continue
                    global_lines.add(key)
                    lines.append(cleaned)
                if sum(len(l) for l in lines) >= 300:
                    blocks.append("\n".join(lines))

    Path(args.out).write_text("\n\n---\n\n".join(blocks), encoding="utf-8")
    print(f"blocks: {len(blocks)}, chars: {sum(len(b) for b in blocks)}")


if __name__ == "__main__":
    main()
