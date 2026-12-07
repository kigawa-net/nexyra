#!/usr/bin/env python3
"""公開 docs のコーパスに、OpenCode の AI ログを混ぜる。

AI ログはメール・IP・トークン等を伏せたうえで、コードブロック・URL・コマンド・
表・英語主体の行を落とし、日本語の散文だけを残す。ブロック間の重複も除去する。

使い方:
    python3 deploy/mix_ai_logs.py --docs /tmp/kigawa-train.txt \
        --out /tmp/kigawa-mixed-train.txt --ratio 0.15
"""
import argparse
import random
import re
from pathlib import Path

NOTES = Path.home() / ".config/opencode/NOTES.md"
CHAT_DIR = Path.home() / ".local/share/opencode/chat-history"


def redact(text: str) -> str:
    text = re.sub(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", "<email>", text)
    text = re.sub(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", "<ip>", text)
    text = re.sub(r"\b(?:sk-|ghp_|gho_|github_pat_|xox[abp]-)[A-Za-z0-9_-]{8,}", "<token>", text)
    text = re.sub(r"(?i)(bearer\s+)[A-Za-z0-9._~+/-]{8,}=*", r"\1<token>", text)
    text = re.sub(r"(?i)(password|passwd|secret|token|api[_-]?key)(\s*[:=]\s*)[^\s,;]{4,}", r"\1\2<redacted>", text)
    text = re.sub(r"\b[0-9a-fA-F]{32,}\b", "<hex>", text)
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
        if len(line) < 16:
            continue
        if re.match(r"^(?:\$|>|\d{1,2}:\d{2}|\d{4}-\d{2}-\d{2}|[0-9a-f]{8,}\b|/[\w./-]+)", line):
            continue
        if line.count("|") >= 3:
            continue
        jp = len(re.findall(r"[\u3040-\u30ff\u4e00-\u9fff]", line))
        visible = len(re.sub(r"\s", "", line))
        if jp < 4 or visible == 0 or jp / visible < 0.15:
            continue
        key = re.sub(r"\s+", "", line)
        if key in seen:
            continue
        seen.add(key)
        out.append(line)
    return out


def ai_blocks() -> list[str]:
    """AI ログをブロック単位に整形する。行とブロックの重複を除く。"""
    sources = []
    if NOTES.exists():
        sources.append(("AI session notes", NOTES.read_text(encoding="utf-8")))
    for file in sorted(CHAT_DIR.glob("*.md")):
        sources.append((f"chat/{file.stem}", file.read_text(encoding="utf-8")))

    global_lines: set[str] = set()
    kept_sets: list[set[str]] = []
    blocks: list[str] = []
    for title, raw in sources:
        lines = []
        for line in clean_lines(raw):
            key = re.sub(r"\s+", "", line)
            if key in global_lines:
                continue
            global_lines.add(key)
            lines.append(line)
        if sum(len(line) for line in lines) < 300:
            continue
        line_set = set(lines)
        if any(
            len(line_set & kept) / max(1, len(line_set | kept)) > 0.55
            for kept in kept_sets
        ):
            continue
        kept_sets.append(line_set)
        blocks.append(f"# {title}\n\n" + "\n".join(lines))
    return blocks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--docs", required=True, help="docs のみのコーパス（--- 区切り）")
    parser.add_argument("--out", required=True, help="出力先")
    parser.add_argument("--ratio", type=float, default=0.18, help="docs に対する AI ログの比率")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    docs = [b for b in Path(args.docs).read_text(encoding="utf-8").split("\n\n---\n\n") if b.strip()]
    docs_chars = sum(len(b) for b in docs)
    target = int(docs_chars * args.ratio)

    candidates = sorted(ai_blocks(), key=len, reverse=True)
    chosen, used = [], 0
    for block in candidates:
        if used >= target:
            break
        if used + len(block) <= int(target * 1.05):
            chosen.append(block)
            used += len(block)
        else:
            cut = block[: target - used]
            cut = cut[: cut.rfind("\n")] if "\n" in cut else cut
            if len(cut) >= 300:
                chosen.append(cut)
                used += len(cut)

    combined = docs + chosen
    random.Random(args.seed).shuffle(combined)
    Path(args.out).write_text("\n\n---\n\n".join(combined), encoding="utf-8")
    print(f"docs: {docs_chars} chars / AI: {used} chars ({used / (docs_chars + used) * 100:.1f}%)")


if __name__ == "__main__":
    main()
