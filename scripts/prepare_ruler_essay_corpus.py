#!/usr/bin/env python3
"""Convert a prebuilt Paul Graham EPUB into RULER's haystack JSON format."""

from __future__ import annotations

import argparse
import json
import re
import zipfile
from html.parser import HTMLParser
from pathlib import Path


class TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.hidden_depth = 0

    def handle_starttag(self, tag: str, attrs) -> None:
        del attrs
        if tag in {"script", "style"}:
            self.hidden_depth += 1
        elif tag in {"p", "div", "h1", "h2", "h3", "li", "br"}:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style"} and self.hidden_depth:
            self.hidden_depth -= 1
        elif tag in {"p", "div", "h1", "h2", "h3", "li"}:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self.hidden_depth:
            self.parts.append(data)

    def text(self) -> str:
        return " ".join("".join(self.parts).split())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epub", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-characters", type=int, default=1_000_000)
    parser.add_argument("--min-articles", type=int, default=200)
    return parser.parse_args()


def chapter_sort_key(name: str) -> tuple[int, str]:
    match = re.search(r"/ch(\d+)\.xhtml$", name)
    return (int(match.group(1)) if match else 10**9, name)


def extract_epub(epub: Path) -> tuple[str, int]:
    with zipfile.ZipFile(epub) as archive:
        chapters = sorted(
            (name for name in archive.namelist() if re.search(r"/ch\d+\.xhtml$", name)),
            key=chapter_sort_key,
        )
        texts: list[str] = []
        for chapter in chapters:
            parser = TextExtractor()
            parser.feed(archive.read(chapter).decode("utf-8", errors="replace"))
            text = parser.text()
            if text:
                texts.append(text)
    return "\n\n".join(texts), len(texts)


def main() -> None:
    args = parse_args()
    if args.min_characters <= 0 or args.min_articles <= 0:
        raise ValueError("minimum sizes must be positive")
    text, articles = extract_epub(args.epub)
    if articles < args.min_articles:
        raise ValueError(
            f"EPUB contains only {articles} article chapters; expected at least {args.min_articles}"
        )
    if len(text) < args.min_characters:
        raise ValueError(
            f"extracted corpus has only {len(text)} characters; expected at least {args.min_characters}"
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"text": text}, ensure_ascii=False), encoding="utf-8")
    print(
        f"Wrote {args.output}: articles={articles}, "
        f"characters={len(text)}, words={len(text.split())}"
    )


if __name__ == "__main__":
    main()
