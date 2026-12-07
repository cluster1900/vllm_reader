#!/usr/bin/env python3
"""Build an A4 PDF edition with cover, clickable TOC, bookmarks, and page numbers."""

from __future__ import annotations

import argparse
from html import escape
import json
import subprocess
import sys
from pathlib import Path

try:
    from .build_html import load_manifest, pandoc_json_to_html, short_label
except ImportError:
    from build_html import load_manifest, pandoc_json_to_html, short_label

ROOT = Path(__file__).resolve().parents[1]


def build_print_css(short_sha: str) -> str:
    return f"""\
@page {{
  size: A4;
  margin: 20mm 16mm 20mm 16mm;
  @top-left {{
    content: "vLLM 源码教程（图文）";
    font-family: "Noto Sans CJK SC", "PingFang SC", sans-serif;
    font-size: 8pt;
    color: #627286;
  }}
  @top-right {{
    content: "vLLM main {short_sha}";
    font-family: "Noto Sans Mono CJK SC", Consolas, monospace;
    font-size: 8pt;
    color: #627286;
  }}
  @bottom-center {{
    content: "第 " counter(page) " / " counter(pages) " 页";
    font-family: "Noto Sans CJK SC", "PingFang SC", sans-serif;
    font-size: 8.5pt;
    color: #58697d;
  }}
}}

@page cover {{
  size: A4;
  margin: 0;
  @top-left {{ content: none; }}
  @top-right {{ content: none; }}
  @bottom-center {{ content: none; }}
}}

@page front {{
  size: A4;
  margin: 20mm 16mm 20mm 16mm;
  @top-left {{ content: none; }}
  @top-right {{ content: none; }}
  @bottom-center {{ content: none; }}
}}

* {{ box-sizing: border-box; }}

body {{
  margin: 0;
  color: #17202a;
  font-family: "Noto Sans CJK SC", "PingFang SC", "Microsoft YaHei", sans-serif;
  font-size: 9.8pt;
  line-height: 1.66;
  word-wrap: break-word;
  overflow-wrap: anywhere;
}}

.cover-page {{
  page: cover;
  width: 210mm;
  height: 297mm;
  display: flex;
  align-items: center;
  justify-content: center;
  background: #0b192b;
  overflow: hidden;
  break-after: page;
}}
.cover-page img {{
  width: 100%;
  height: 100%;
  object-fit: cover;
  display: block;
  margin: 0;
}}

.colophon-page {{
  page: front;
  break-after: page;
  padding-top: 28mm;
}}
.colophon-kicker {{
  font-family: "Noto Sans Mono CJK SC", Consolas, monospace;
  font-size: 8.5pt;
  letter-spacing: 0.14em;
  text-transform: uppercase;
  color: #1466e8;
  margin: 0 0 8mm;
}}
.colophon-title {{
  font-size: 26pt;
  line-height: 1.25;
  margin: 0 0 4mm;
  color: #101d2e;
  border: 0;
  padding: 0;
}}
.colophon-subtitle {{
  font-size: 13pt;
  color: #4f6176;
  margin: 0 0 14mm;
}}
.colophon-meta {{
  border-top: 1.5px solid #1466e8;
  border-bottom: 1px solid #d5dce4;
  padding: 6mm 0;
  margin: 8mm 0 10mm;
  font-size: 9.5pt;
  line-height: 1.85;
}}
.colophon-meta p {{ margin: 1.5mm 0; }}
.colophon-note {{
  font-size: 9pt;
  color: #58697d;
  line-height: 1.75;
}}

.toc-page {{
  break-after: page;
}}
.toc-heading {{
  font-size: 18pt;
  margin: 0 0 6mm;
  padding-bottom: 3mm;
  border-bottom: 2px solid #1466e8;
  color: #101d2e;
}}
.toc-list {{
  list-style: none;
  margin: 0;
  padding: 0;
}}
.toc-part {{
  margin: 3.5mm 0 2mm;
  break-inside: avoid;
}}
.toc-part > a {{
  font-weight: 700;
  font-size: 10.2pt;
  color: #101d2e;
  text-decoration: none;
}}
.toc-sub {{
  list-style: none;
  margin: 1mm 0 0 5mm;
  padding: 0;
  columns: 2;
  column-gap: 8mm;
}}
.toc-sub li {{
  margin: 0.8mm 0;
  font-size: 8.6pt;
  line-height: 1.45;
  break-inside: avoid;
}}
.toc-sub a {{
  color: #3d5168;
  text-decoration: none;
}}

.chapter-section {{
  break-before: page;
}}

h1, h2, h3, h4 {{
  line-height: 1.3;
  break-after: avoid;
  page-break-after: avoid;
}}
h1 {{
  font-size: 18pt;
  margin: 0 0 6mm;
  padding-bottom: 2.5mm;
  border-bottom: 2px solid #2e8b57;
  color: #101d2e;
}}
h2 {{
  font-size: 13pt;
  margin: 7mm 0 3mm;
  padding-bottom: 1mm;
  border-bottom: 0.6pt solid #dfe5ed;
  color: #1f4f3b;
}}
h3 {{
  font-size: 11pt;
  margin: 5mm 0 2mm;
  color: #18324c;
}}
h4 {{
  font-size: 10pt;
  margin: 4mm 0 1.5mm;
}}

a {{
  color: #1466e8;
  text-decoration: none;
}}

p {{ margin: 2.2mm 0; orphans: 2; widows: 2; }}
ul, ol {{ margin: 2mm 0; padding-left: 5.5mm; }}
li {{ margin: 1mm 0; }}

blockquote {{
  margin: 3.5mm 0;
  padding: 2.5mm 4mm;
  border-left: 3pt solid #2e8b57;
  background: #f4f7f5;
  break-inside: avoid;
}}
blockquote p:first-child {{ margin-top: 0; }}
blockquote p:last-child {{ margin-bottom: 0; }}

code {{
  font-family: "Noto Sans Mono CJK SC", "SFMono-Regular", Consolas, monospace;
  font-size: 8.6pt;
  background: #f1f4f8;
  padding: 0.3mm 1mm;
  border-radius: 2pt;
}}

pre {{
  margin: 3mm 0;
  padding: 3mm 3.5mm;
  background: #f4f6f8;
  border: 0.6pt solid #d5d8dc;
  border-radius: 3pt;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
  font-size: 8.2pt;
  line-height: 1.5;
}}
pre code {{
  background: transparent;
  padding: 0;
  font-size: inherit;
}}

table {{
  width: 100%;
  border-collapse: collapse;
  margin: 3.5mm 0;
  font-size: 8.6pt;
  line-height: 1.48;
}}
thead {{ display: table-header-group; }}
tr {{ break-inside: avoid; }}
th, td {{
  border: 0.6pt solid #bfc5c9;
  padding: 1.6mm 2.2mm;
  vertical-align: top;
  text-align: left;
  word-break: break-word;
}}
th {{
  background: #eaf2ee;
  font-weight: 700;
}}

img {{
  max-width: 100%;
  height: auto;
}}
img.diagram, figure img {{
  display: block;
  max-width: 100%;
  max-height: 205mm;
  width: auto;
  height: auto;
  margin: 3.5mm auto;
  break-inside: avoid;
}}
figure {{
  margin: 3.5mm 0;
  text-align: center;
  break-inside: avoid;
}}
figcaption {{
  font-size: 8.5pt;
  color: #58697d;
  margin-top: 1.5mm;
}}

img.math-inline {{
  display: inline;
  max-width: none;
  margin: 0 0.08em;
}}
img.math-display {{
  display: block;
  max-width: 100%;
  height: auto;
  margin: 3mm auto;
  break-inside: avoid;
}}

details {{
  margin: 3mm 0;
  padding: 2.5mm 3.5mm;
  border: 0.6pt solid #d5d8dc;
  background: #f8fafc;
}}
"""


def build_toc_html(parts: list[dict]) -> str:
    items: list[str] = []
    for part in parts:
        h1_id = next((h["id"] for h in part["headings"] if h["level"] == 1), "")
        h2s = [h for h in part["headings"] if h["level"] == 2]
        sub_html = ""
        if h2s:
            sub_items = [
                f'<li><a href="#{escape(h["id"])}">{escape(h["text"])}</a></li>'
                for h in h2s
            ]
            sub_html = '<ul class="toc-sub">' + "".join(sub_items) + "</ul>"
        items.append(
            f'<li class="toc-part"><a href="#{escape(h1_id)}">{escape(short_label(part))}</a>{sub_html}</li>'
        )
    return '<nav class="toc-page"><div class="toc-heading">目录</div><ul class="toc-list">' + "".join(items) + "</ul></nav>"


def write_print_html(stage: Path, print_html_path: Path) -> dict:
    manifest = load_manifest(stage)
    parts = manifest["parts"]
    source_commit = manifest.get("source_commit", "")
    short_sha = source_commit[:8] if source_commit else "unknown"
    reader_commit = manifest.get("reader_commit", "")[:8]

    cover_uri = (ROOT / "epub" / "cover-imagegen.png").resolve().as_uri()
    media_base_uri = (stage / "media").resolve().as_uri()

    chapters_html: list[str] = []
    for part in parts:
        raw = pandoc_json_to_html(stage / part["json_path"])
        raw = raw.replace('src="media/', f'src="{media_base_uri}/')
        # Expand <details> blocks so self-check answers remain readable in PDF print.
        raw = raw.replace("<details>", "<details open>")
        chapters_html.append(f'<section class="chapter-section">{raw}</section>')

    metadata_text = (ROOT / "epub" / "metadata.yaml").read_text(encoding="utf-8")
    date_line = next(
        (line.split(":", 1)[1].strip().strip('"') for line in metadata_text.splitlines() if line.startswith("date:")),
        "2026-12-07",
    )

    html = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <title>vLLM 源码教程（图文）</title>
  <style>
{build_print_css(short_sha)}
  </style>
</head>
<body>
  <section class="cover-page">
    <img src="{escape(cover_uri)}" alt="vLLM 源码教程封面" />
  </section>
  <section class="colophon-page">
    <p class="colophon-kicker">SOURCE-GROUNDED VLLM GUIDE · A4 EDITION</p>
    <div class="colophon-title">vLLM 源码教程（图文）</div>
    <p class="colophon-subtitle">从 Transformer 推理到调度、KV Cache、PagedAttention 与多 GPU</p>
    <div class="colophon-meta">
      <p><strong>作者：</strong>Hawk Wu（hawk.wu525@gmail.com）</p>
      <p><strong>上游源码基线：</strong><code>vllm-project/vllm@{escape(source_commit)}</code></p>
      <p><strong>教程仓库提交：</strong><code>cluster1900/vllm_reader@{escape(reader_commit)}</code></p>
      <p><strong>构建日期：</strong>{escape(date_line)}</p>
      <p><strong>在线阅读：</strong>https://cluster1900.github.io/vllm_reader/</p>
      <p><strong>开源仓库：</strong>https://github.com/cluster1900/vllm_reader</p>
    </div>
    <p class="colophon-note">
      本书面向具备 Python 基础、刚上手大模型推理系统的读者，沿着一次请求的完整生命周期讲解 vLLM V1
      的架构与源码实现。所有图示与数学公式均在构建期预渲染为矢量 SVG，不依赖在线脚本。章节标注为
      <code>draft</code> 表示静态源码核对与 CPU 教学验证已完成，真实 NVIDIA GPU / NCCL 运行验证尚未全部执行。
    </p>
  </section>
  {build_toc_html(parts)}
  {"".join(chapters_html)}
</body>
</html>
"""
    print_html_path.parent.mkdir(parents=True, exist_ok=True)
    print_html_path.write_text(html, encoding="utf-8")
    return manifest


def build_pdf(stage: Path, output: Path, puppeteer_config: Path | None = None) -> None:
    print_html = ROOT / "build" / "pdf-src" / "print.html"
    write_print_html(stage, print_html)
    cmd = ["node", str(ROOT / "scripts" / "render_pdf.cjs"), str(print_html), str(output)]
    if puppeteer_config is not None:
        cmd.append(str(puppeteer_config))
    print("+", " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)
    if not output.is_file() or output.stat().st_size < 10_000:
        raise RuntimeError(f"Generated PDF is missing or unexpectedly small: {output}")
    if output.read_bytes()[:5] != b"%PDF-":
        raise RuntimeError(f"Generated file is not a valid PDF: {output}")
    size_mb = output.stat().st_size / (1024 * 1024)
    print(f"Built A4 PDF ({size_mb:.2f} MiB) at {output}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=Path, default=ROOT / "build" / "epub-src")
    parser.add_argument("--output", type=Path, default=ROOT / "dist" / "vllm-source-guide.pdf")
    parser.add_argument("--puppeteer-config", type=Path, default=None)
    args = parser.parse_args()
    build_pdf(
        args.stage.resolve(),
        args.output.resolve(),
        args.puppeteer_config.resolve() if args.puppeteer_config else None,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
