"""Check Markdown links, example syntax and the two root README files."""

import ast
import os
import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
AGENT = "src/opensentia/AGENT.md"
MD = MarkdownIt("commonmark", {"html": True}).enable("table")


def slug(text):
    return re.sub(r"[^\w -]", "", text.lower()).replace(" ", "-")


def target(source, url):
    parts = urlsplit(url)
    if parts.scheme in {"http", "https", "mailto"}:
        return None
    if parts.scheme or parts.netloc or url.startswith("/") or "\\" in url:
        raise ValueError(f"Not a repository link: {source} -> {url}")
    current = ROOT / source
    if parts.path:
        current = current.parent
        for name in Path(unquote(parts.path)).parts:
            if name == "..":
                current = current.parent
            else:
                if name not in os.listdir(current):
                    raise ValueError(f"Missing or wrong case: {source} -> {url}")
                current = current / name
            if current.is_symlink() or not current.resolve().is_relative_to(ROOT):
                raise ValueError(f"Link escaped root: {url}")
    if not current.is_file():
        raise ValueError(f"Expected file: {source} -> {url}")
    return current.relative_to(ROOT).as_posix(), unquote(parts.fragment)


def plain(token):
    return "".join(t.content for t in token.children or [] if t.type in {"text", "code_inline"})


def parse(path):
    raw = (ROOT / path).read_text(encoding="utf8")
    tokens = MD.parse(raw)
    anchors = set()
    links = []
    blocks = 0
    for n, token in enumerate(tokens):
        if token.type == "heading_open":
            name = plain(tokens[n + 1])
            anchor = slug(name)
            suffix = 0
            while anchor in anchors:
                suffix += 1
                anchor = f"{slug(name)}-{suffix}"
            if not anchor:
                raise ValueError(f"Invalid heading in {path}: {name}")
            anchors.add(anchor)
        if token.type == "fence" and token.info == "python":
            ast.parse(token.content, filename=path)
            blocks += 1
            if not (
                n
                and tokens[n - 1].type == "html_block"
                and re.match(
                    r"<!-- (run|repo|hardware|requires|illustration): ", tokens[n - 1].content
                )
            ):
                raise ValueError(f"Classify the Python snippet at {path}:{token.map[0] + 1}")
        for node in [token, *(token.children or [])]:
            for key in ("href", "src"):
                if node.attrGet(key):
                    links.append(node.attrGet(key))
            if node.type.startswith("html_"):
                links.extend(re.findall(r'(?:href|src|srcset)="([^"]+)"', node.content))
    examples = [(t.info, t.content) for t in tokens if t.type == "fence"]
    return examples, anchors, links, blocks


def main():
    files = {
        p.relative_to(ROOT).as_posix()
        for folder in (ROOT, DOCS, ROOT / "src" / "opensentia" / "docs")
        for p in folder.glob("*.md")
    }
    translations = {p for p in files if p.endswith(".zh-CN.md")}
    if translations != {"README.zh-CN.md"} or any((DOCS / "package").glob("*.zh-CN.md")):
        raise ValueError("Only the root README has a translation in the repository.")
    pages = {path: parse(path) for path in sorted(files | {AGENT})}
    english, chinese = pages["README.md"], pages["README.zh-CN.md"]
    if "README.zh-CN.md" not in english[2] or "README.md" not in chinese[2]:
        raise ValueError("Link the two root README files to each other.")
    if english[0] != chinese[0]:
        raise ValueError("Code differs between the root README files.")
    count = 0
    for name, (_, _, links, _) in pages.items():
        for url in links:
            dest = target(name, url)
            if dest is None:
                continue
            path, anchor = dest
            count += 1
            if name.startswith("src/opensentia/") and not path.startswith("src/opensentia/"):
                raise ValueError(f"Installed reference depends on a checkout: {name} -> {url}")
            if anchor and (path not in pages or anchor not in pages[path][1]):
                raise ValueError(f"Missing anchor: {name} -> {url}")
            if (
                path.startswith("docs/")
                and path not in pages
                and not path.startswith("docs/assets/")
            ):
                raise ValueError(f"Unexpected documentation link: {name} -> {url}")
    blocks = sum(page[3] for page in pages.values())
    print(f"{len(pages)} documents, {count} local links, {blocks} Python blocks checked.")


if __name__ == "__main__":
    main()
