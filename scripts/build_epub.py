#!/usr/bin/env python3
"""Build an EPUB3 edition with Mermaid diagrams rendered as SVG."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

try:
    from .epub_content import (
        source_paths,
        annotate_document,
        ast_nodes,
        prefix,
        rewrite_links,
        stamp_mermaid,
        add_legacy_cover_metadata,
    )
    from .math_support import (
        check_math,
        formula_counts,
        math_nodes,
        normalized_tex,
        read_document,
        render_document_math,
    )
except ImportError:
    from epub_content import (
        source_paths,
        annotate_document,
        ast_nodes,
        prefix,
        rewrite_links,
        stamp_mermaid,
        add_legacy_cover_metadata,
    )
    from math_support import (
        check_math,
        formula_counts,
        math_nodes,
        normalized_tex,
        read_document,
        render_document_math,
    )


ROOT = Path(__file__).resolve().parents[1]
CHAPTERS = (
    "01-transformer-inference",
    "02-vllm-architecture",
    "03-engine-core",
    "04-scheduler",
    "05-kv-cache",
    "06-paged-attention",
    "07-model-execution",
    "08-compile-cuda-graph",
    "09-distributed",
    "10-experiments",
)
MERMAID_RE = re.compile(r"```mermaid\s*\n(.*?)\n```", re.DOTALL)
IMAGE_RE = re.compile(r"!\[([^\]\n]*)\]\(([^)\n]+)\)")


def strip_frontmatter(text: str) -> str:
    if not text.startswith("---\n"):
        return text
    end = text.find("\n---\n", 4)
    if end == -1:
        raise ValueError("unclosed YAML frontmatter")
    return text[end + 5 :]


def run(command: list[str]) -> None:
    print("+", " ".join(command))
    subprocess.run(command, cwd=ROOT, check=True)


def resolve_puppeteer_config(stage: Path, explicit: Path | None = None) -> Path:
    """Use explicit/repo puppeteer config when its browser exists, else auto-detect Chrome."""
    config_path = explicit or (ROOT / "epub" / "puppeteer-config.json")
    try:
        data = json.loads(config_path.read_text(encoding="utf-8"))
        exe = data.get("executablePath")
        if exe and Path(exe).is_file():
            return config_path
    except (OSError, json.JSONDecodeError):
        pass

    for candidate in ("google-chrome", "chromium", "chromium-browser"):
        found = shutil.which(candidate)
        if found:
            resolved = stage / "puppeteer-config.auto.json"
            resolved.write_text(
                json.dumps(
                    {
                        "executablePath": found,
                        "args": ["--no-sandbox", "--disable-dev-shm-usage"],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            return resolved
    return config_path


def _render_single_mermaid(
    mmdc: Path,
    source: Path,
    output: Path,
    mermaid_code: str,
    puppeteer_config: Path,
) -> None:
    source.write_text(mermaid_code.strip() + "\n", encoding="utf-8")
    run(
        [
            str(mmdc),
            "--input",
            str(source),
            "--output",
            str(output),
            "--backgroundColor",
            "white",
            "--configFile",
            str(ROOT / "epub" / "mermaid-config.json"),
            "--puppeteerConfigFile",
            str(puppeteer_config),
        ]
    )
    stamp_mermaid(output, mermaid_code)
    source.unlink()


def render_mermaid(
    text: str,
    chapter_name: str,
    media_dir: Path,
    mmdc: Path,
    puppeteer_config: Path | None = None,
    workers: int = 1,
) -> str:
    matches = list(MERMAID_RE.finditer(text))
    if not matches:
        return text

    pup = puppeteer_config or (ROOT / "epub" / "puppeteer-config.json")
    jobs: list[tuple[int, Path, Path, str]] = []
    for counter, match in enumerate(matches, 1):
        stem = f"diagram-{counter:02d}"
        jobs.append(
            (counter, media_dir / f"{stem}.mmd", media_dir / f"{stem}.svg", match.group(1))
        )

    if workers > 1 and len(jobs) > 1:
        with ThreadPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
            futures = [
                pool.submit(_render_single_mermaid, mmdc, src, out, code, pup)
                for _, src, out, code in jobs
            ]
            for fut in futures:
                fut.result()
    else:
        for _, src, out, code in jobs:
            _render_single_mermaid(mmdc, src, out, code, pup)

    counter = 0

    def replace(match: re.Match[str]) -> str:
        nonlocal counter
        counter += 1
        return f"![{chapter_name} 图 {counter}](media/{chapter_name}/diagram-{counter:02d}.svg){{.diagram}}"

    return MERMAID_RE.sub(replace, text)


def normalize_display_math(text: str) -> str:
    """Require native Markdown math; never hide invalid source behind conversion."""

    errors = check_math(text)
    if errors:
        raise ValueError("Invalid Markdown math: " + "; ".join(errors))
    return text


def copy_images(text: str, source_path: Path, chapter_name: str, media_dir: Path) -> str:
    def replace(match: re.Match[str]) -> str:
        alt, target = match.groups()
        if target.startswith(("http://", "https://", "data:")):
            return match.group(0)
        clean_target = target.split("#", 1)[0]
        source_image = (source_path.parent / clean_target).resolve()
        if not source_image.is_file():
            raise FileNotFoundError(f"missing image in {source_path}: {target}")
        destination = media_dir / source_image.name
        if source_image != destination:
            shutil.copy2(source_image, destination)
        return f"![{alt}](media/{chapter_name}/{destination.name})"

    return IMAGE_RE.sub(replace, text)


def make_intro() -> str:
    """The reading guide is Markdown source, just like every chapter."""
    return (ROOT / "book" / "reading-guide.md").read_text(encoding="utf-8")


def _inline_text(inlines: list[dict]) -> str:
    parts: list[str] = []
    for node in inlines:
        kind = node.get("t")
        if kind in {"Str", "Code"}:
            parts.append(node["c"] if kind == "Str" else node["c"][1])
        elif kind in {"Space", "SoftBreak", "LineBreak"}:
            parts.append(" ")
        elif kind == "Math":
            parts.append(node["c"][1])
        elif kind == "Image":
            parts.append(_inline_text(node["c"][1]))
        elif kind in {"Emph", "Strong", "Strikeout", "Superscript", "Subscript", "SmallCaps"}:
            parts.append(_inline_text(node["c"]))
        elif kind == "Quoted":
            parts.append(_inline_text(node["c"][1]))
        elif kind in {"Link", "Span"}:
            parts.append(_inline_text(node["c"][1]))
    return " ".join("".join(parts).split())


def extract_headings(document: dict) -> list[dict]:
    headings: list[dict] = []
    for header in ast_nodes(document, "Header"):
        level, attrs, inlines = header["c"]
        if level <= 3:
            headings.append(
                {
                    "level": level,
                    "id": attrs[0],
                    "text": _inline_text(inlines),
                }
            )
    return headings


def build(
    output: Path,
    keep_stage: bool,
    workers: int = 4,
    puppeteer_config: Path | None = None,
    skip_checks: bool = False,
) -> None:
    pandoc = Path(shutil.which("pandoc") or "")
    mmdc = ROOT / "node_modules" / ".bin" / "mmdc"
    if not pandoc.is_file():
        raise RuntimeError("pandoc is required")
    if not mmdc.is_file():
        raise RuntimeError("Mermaid CLI is missing; run 'pnpm install' first")

    if not skip_checks:
        run([sys.executable, str(ROOT / "scripts" / "enrich_pedagogy.py"), "--check"])
        run([sys.executable, str(ROOT / "scripts" / "check_book.py")])

    stage = ROOT / "build" / "epub-src"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    resolved_puppeteer = resolve_puppeteer_config(stage, puppeteer_config)

    staged_markdown = []
    prepared = []
    anchors = {}
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()

    for index, source in enumerate(source_paths(ROOT)):
        chapter_name = source.parent.name if source.name == "README.md" else source.stem
        text = normalize_display_math(strip_frontmatter(source.read_text(encoding="utf-8")))
        media_dir = stage / "media" / chapter_name
        media_dir.mkdir(parents=True)
        text = copy_images(text, source, chapter_name, media_dir)
        text = render_mermaid(
            text,
            chapter_name,
            media_dir,
            mmdc,
            puppeteer_config=resolved_puppeteer,
            workers=workers,
        )
        destination = stage / f"{index:02d}-{chapter_name}.md"
        destination.write_text(text.rstrip() + "\n", encoding="utf-8")
        staged_markdown.append(destination)
        part = read_document([destination])
        anchors[source.resolve()] = annotate_document(part, source, ROOT, revision)
        prepared.append((source, chapter_name, part))

    for source, _, part in prepared:
        rewrite_links(part, source, ROOT, revision, anchors)

    document = {
        "pandoc-api-version": prepared[0][2]["pandoc-api-version"],
        "meta": {},
        "blocks": [block for _, _, part in prepared for block in part["blocks"]],
    }
    expected_math = formula_counts([path.read_text(encoding="utf-8") for path in staged_markdown])
    parsed_math = Counter(
        (node["c"][0]["t"] == "DisplayMath", normalized_tex(node["c"][1]))
        for node in math_nodes(document)
    )
    if parsed_math != expected_math:
        raise ValueError("Pandoc math nodes do not match the Markdown formulas")
    formulas = render_document_math(document, stage)
    print(f"Rendered {len(formulas)} math occurrences as self-contained SVG.")
    document_path = stage / "book.json"
    document_path.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")

    # Save per-chapter ASTs and manifest so HTML and PDF builders reuse the exact verified stage.
    chapters_dir = stage / "chapters"
    chapters_dir.mkdir(parents=True, exist_ok=True)
    source_map = json.loads((ROOT / "meta" / "chapter-source-map.json").read_text(encoding="utf-8"))
    manifest_parts = []
    for index, (source, slug, part) in enumerate(prepared):
        headings = extract_headings(part)
        title = next((h["text"] for h in headings if h["level"] == 1), slug)
        part_json = chapters_dir / f"{index:02d}-{slug}.json"
        part_json.write_text(json.dumps(part, ensure_ascii=False), encoding="utf-8")
        manifest_parts.append(
            {
                "index": index,
                "slug": slug,
                "title": title,
                "source_path": source.relative_to(ROOT).as_posix(),
                "anchor_prefix": prefix(source),
                "json_path": part_json.relative_to(stage).as_posix(),
                "headings": headings,
            }
        )
    (stage / "manifest.json").write_text(
        json.dumps(
            {
                "reader_commit": revision,
                "source_commit": source_map.get("source_commit", ""),
                "parts": manifest_parts,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        str(pandoc),
        "--from=json",
        "--to=epub3",
        "--toc",
        "--toc-depth=2",
        "--split-level=1",
        "--template",
        str(ROOT / "epub" / "template.xhtml"),
        "--metadata-file",
        str(ROOT / "epub" / "metadata.yaml"),
        "--css",
        str(ROOT / "epub" / "style.css"),
        "--epub-cover-image",
        str(ROOT / "epub" / "cover-imagegen.png"),
        "--resource-path",
        str(stage),
        "--output",
        str(output),
        str(document_path),
    ]
    run(command)
    add_legacy_cover_metadata(output)
    run([sys.executable, str(ROOT / "scripts" / "check_epub.py"), str(output)])

    if not keep_stage:
        shutil.rmtree(stage)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "dist" / "vllm-source-guide.epub",
    )
    parser.add_argument("--keep-stage", action="store_true")
    parser.add_argument(
        "--workers",
        type=int,
        default=min(4, max(1, os.cpu_count() or 1)),
        help="Parallel Mermaid rendering workers (default: min(4, cpu_count))",
    )
    parser.add_argument("--puppeteer-config", type=Path, default=None)
    parser.add_argument(
        "--skip-checks",
        action="store_true",
        help="Skip enrich_pedagogy/check_book pre-checks (for environments without ../vllm).",
    )
    args = parser.parse_args()
    build(
        args.output.resolve(),
        args.keep_stage,
        workers=max(1, args.workers),
        puppeteer_config=args.puppeteer_config.resolve() if args.puppeteer_config else None,
        skip_checks=args.skip_checks,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
