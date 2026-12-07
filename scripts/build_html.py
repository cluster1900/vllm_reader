#!/usr/bin/env python3
"""Build the GitHub Pages multi-page HTML reader and standalone offline HTML edition."""

from __future__ import annotations

import argparse
import base64
from html import escape
import json
import mimetypes
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
READER_REPO = "https://github.com/cluster1900/vllm_reader"
RELEASES_URL = f"{READER_REPO}/releases/latest"

ANCHOR_HREF_RE = re.compile(r'href="#([^"]+)"')
IMG_SRC_RE = re.compile(r'(<img\b[^>]*?\bsrc=")([^"]+)(")')

READER_CSS = """\
:root {
  --bg: #f5f7fb;
  --surface: #ffffff;
  --surface-alt: #eef3f9;
  --ink: #101d2e;
  --muted: #58697d;
  --line: #dfe5ed;
  --blue: #1466e8;
  --blue-soft: #eaf2ff;
  --cyan: #00a7c5;
  --green: #1f6f50;
  --green-soft: #eef7f2;
  --orange: #f08a47;
  --code-bg: #f1f4f8;
  --serif: Georgia, 'Songti SC', serif;
  --mono: 'SFMono-Regular', 'JetBrains Mono', 'DM Mono', Consolas, 'Noto Sans Mono CJK SC', monospace;
  --sans: 'Noto Sans CJK SC', 'Noto Sans SC', 'PingFang SC', 'Microsoft YaHei', -apple-system, BlinkMacSystemFont, sans-serif;
  color-scheme: light;
}

body.dark {
  --bg: #0a1523;
  --surface: #101f31;
  --surface-alt: #16283e;
  --ink: #eaf2fb;
  --muted: #93a7be;
  --line: #24384f;
  --blue: #5ca2ff;
  --blue-soft: #152d4b;
  --cyan: #5ed4e2;
  --green: #69d2a2;
  --green-soft: #122c28;
  --code-bg: #0d1a2a;
  color-scheme: dark;
}

* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--ink);
  font-family: var(--sans);
  font-size: 16px;
  line-height: 1.78;
}

.progress {
  position: fixed;
  inset: 0 0 auto;
  height: 3px;
  z-index: 60;
  pointer-events: none;
}
.progress span {
  display: block;
  height: 100%;
  width: 0;
  background: linear-gradient(90deg, var(--cyan), var(--blue), var(--orange));
}

.topbar {
  position: sticky;
  top: 0;
  z-index: 40;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 14px;
  height: 60px;
  padding: 0 22px;
  background: color-mix(in srgb, var(--surface) 90%, transparent);
  border-bottom: 1px solid var(--line);
  backdrop-filter: blur(14px);
}
.topbar-left, .topbar-right {
  display: flex;
  align-items: center;
  gap: 12px;
  min-width: 0;
}
.brand {
  display: inline-flex;
  align-items: center;
  gap: 10px;
  color: inherit;
  text-decoration: none;
  font-weight: 700;
  font-size: 14px;
  white-space: nowrap;
}
.brand-mark {
  display: grid;
  place-items: center;
  width: 28px;
  height: 28px;
  border-radius: 8px;
  background: var(--ink);
  color: var(--surface);
  font-family: var(--serif);
  font-size: 20px;
  font-weight: 700;
  transform: rotate(-6deg);
}
.crumb {
  color: var(--muted);
  font-size: 13px;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.top-link {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 6px 12px;
  border: 1px solid var(--line);
  border-radius: 999px;
  color: var(--ink);
  text-decoration: none;
  font-size: 12px;
  font-weight: 600;
  white-space: nowrap;
}
.top-link:hover {
  border-color: var(--blue);
  color: var(--blue);
}
.top-link-primary {
  background: var(--blue);
  border-color: var(--blue);
  color: #fff;
}
.top-link-primary:hover {
  color: #fff;
  opacity: 0.92;
}
.icon-btn {
  display: inline-grid;
  place-items: center;
  width: 34px;
  height: 34px;
  padding: 0;
  border: 1px solid var(--line);
  border-radius: 8px;
  background: var(--surface);
  color: var(--ink);
  cursor: pointer;
  font-size: 15px;
}
.icon-btn:hover { border-color: var(--blue); color: var(--blue); }
.menu-btn { display: none; }

.layout {
  display: grid;
  grid-template-columns: 290px minmax(0, 1fr);
  max-width: 1380px;
  margin: 0 auto;
  min-height: calc(100vh - 60px);
}

.sidebar {
  position: sticky;
  top: 60px;
  height: calc(100vh - 60px);
  overflow-y: auto;
  padding: 20px 16px 36px;
  border-right: 1px solid var(--line);
  background: var(--surface);
}
.sidebar-section-label {
  margin: 14px 8px 8px;
  color: var(--muted);
  font-family: var(--mono);
  font-size: 11px;
  letter-spacing: 0.08em;
  text-transform: uppercase;
}
.toc-filter {
  width: 100%;
  padding: 8px 10px;
  margin-bottom: 12px;
  border: 1px solid var(--line);
  border-radius: 7px;
  background: var(--bg);
  color: var(--ink);
  font-size: 13px;
}
.nav-list {
  list-style: none;
  margin: 0;
  padding: 0;
}
.nav-item > a {
  display: flex;
  align-items: baseline;
  gap: 8px;
  padding: 7px 10px;
  border-radius: 7px;
  color: var(--ink);
  text-decoration: none;
  font-size: 13.5px;
  line-height: 1.45;
}
.nav-item > a:hover {
  background: var(--surface-alt);
  color: var(--blue);
}
.nav-item.active > a {
  background: var(--blue-soft);
  color: var(--blue);
  font-weight: 700;
}
.nav-sub {
  list-style: none;
  margin: 4px 0 8px 14px;
  padding: 0 0 0 10px;
  border-left: 1px solid var(--line);
}
.nav-sub a {
  display: block;
  padding: 3.5px 6px;
  border-radius: 5px;
  color: var(--muted);
  text-decoration: none;
  font-size: 12.5px;
  line-height: 1.4;
}
.nav-sub a:hover, .nav-sub a.active {
  color: var(--blue);
  background: var(--surface-alt);
}
.nav-sub li.level-3 a {
  padding-left: 14px;
  font-size: 12px;
}

.main-wrap {
  min-width: 0;
  padding: 36px 42px 72px;
}
.article {
  max-width: 860px;
  margin: 0 auto;
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 12px;
  padding: 40px 46px 48px;
  box-shadow: 0 8px 28px rgba(16, 29, 46, 0.04);
}
body.dark .article { box-shadow: none; }

.article h1, .article h2, .article h3, .article h4 {
  scroll-margin-top: 76px;
  line-height: 1.32;
  letter-spacing: -0.02em;
}
.article h1 {
  margin-top: 0;
  padding-bottom: 14px;
  font-size: clamp(26px, 3vw, 34px);
  border-bottom: 2px solid var(--blue);
}
.article h2 {
  margin-top: 2.2em;
  padding-bottom: 6px;
  font-size: 22px;
  border-bottom: 1px solid var(--line);
  color: var(--ink);
}
.article h3 {
  margin-top: 1.65em;
  font-size: 18px;
}
.article h4 {
  margin-top: 1.3em;
  font-size: 16px;
}
.article a {
  color: var(--blue);
  text-decoration: underline;
  text-underline-offset: 2px;
}
.article p { margin: 0.95em 0; }
.article ul, .article ol { padding-left: 1.5em; }
.article li { margin: 0.35em 0; }

.article blockquote {
  margin: 1.25em 0;
  padding: 12px 16px;
  border-left: 4px solid var(--green);
  border-radius: 0 8px 8px 0;
  background: var(--green-soft);
}
.article blockquote p:first-child { margin-top: 0; }
.article blockquote p:last-child { margin-bottom: 0; }

.article code {
  font-family: var(--mono);
  font-size: 0.88em;
  padding: 0.12em 0.36em;
  border-radius: 5px;
  background: var(--code-bg);
  overflow-wrap: anywhere;
}
.article pre {
  margin: 1.15em 0;
  padding: 14px 16px;
  overflow-x: auto;
  border: 1px solid var(--line);
  border-radius: 8px;
  background: var(--code-bg);
  line-height: 1.55;
}
.article pre code {
  padding: 0;
  background: transparent;
  font-size: 13.5px;
  overflow-wrap: normal;
}

.table-wrap {
  width: 100%;
  overflow-x: auto;
  margin: 1.2em 0;
}
.article table {
  width: 100%;
  border-collapse: collapse;
  font-size: 14px;
  line-height: 1.55;
}
.article th, .article td {
  border: 1px solid var(--line);
  padding: 8px 11px;
  text-align: left;
  vertical-align: top;
}
.article th {
  background: var(--surface-alt);
  font-weight: 700;
}
.article td code, .article th code {
  word-break: break-word;
}

.article img {
  max-width: 100%;
  height: auto;
}
.article img.diagram,
.article figure img {
  display: block;
  margin: 1.2em auto;
  padding: 12px;
  background: #ffffff;
  border: 1px solid var(--line);
  border-radius: 10px;
}
.article figure {
  margin: 1.2em 0;
  text-align: center;
}
.article figcaption {
  color: var(--muted);
  font-size: 13px;
  margin-top: 6px;
}
.article img.math-inline {
  display: inline;
  max-width: none;
  margin: 0 0.08em;
  padding: 0;
  background: transparent;
  border: 0;
}
.article img.math-display {
  display: block;
  max-width: 100%;
  height: auto;
  margin: 1.1em auto;
  padding: 0;
  background: transparent;
  border: 0;
}
body.dark .article img.math-inline,
body.dark .article img.math-display {
  filter: invert(0.92);
}

.article details {
  margin: 1em 0;
  padding: 10px 14px;
  border: 1px solid var(--line);
  border-radius: 8px;
  background: var(--surface-alt);
}
.article summary {
  cursor: pointer;
  font-weight: 600;
}

.pager {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 14px;
  max-width: 860px;
  margin: 22px auto 0;
}
.pager a {
  display: block;
  padding: 16px 18px;
  border: 1px solid var(--line);
  border-radius: 10px;
  background: var(--surface);
  color: var(--ink);
  text-decoration: none;
  transition: border-color 0.2s ease, transform 0.2s ease;
}
.pager a:hover {
  border-color: var(--blue);
  transform: translateY(-2px);
}
.pager small {
  display: block;
  color: var(--muted);
  font-family: var(--mono);
  font-size: 11px;
  margin-bottom: 4px;
}
.pager strong {
  font-size: 14.5px;
}
.pager .next { text-align: right; }

.cover-hero {
  display: grid;
  grid-template-columns: 200px 1fr;
  gap: 28px;
  align-items: center;
  padding: 28px 32px;
  margin-bottom: 34px;
  border: 1px solid var(--line);
  border-radius: 12px;
  background: linear-gradient(135deg, var(--blue-soft) 0%, var(--surface) 65%);
}
.cover-hero img {
  width: 200px;
  border-radius: 8px;
  border: 4px solid #fff;
  box-shadow: 0 10px 26px rgba(16, 29, 46, 0.16);
}
.cover-hero h1 {
  border: 0;
  padding: 0;
  margin: 0 0 8px;
}
.cover-meta {
  color: var(--muted);
  font-size: 13.5px;
  margin: 6px 0 0;
}
.chapter-divider {
  margin: 56px 0 42px;
  border: 0;
  border-top: 2px dashed var(--line);
}

.backdrop {
  display: none;
  position: fixed;
  inset: 60px 0 0;
  z-index: 30;
  background: rgba(10, 21, 35, 0.45);
}

@media (max-width: 980px) {
  .layout { grid-template-columns: 1fr; }
  .menu-btn { display: inline-grid; }
  .sidebar {
    position: fixed;
    top: 60px;
    left: 0;
    width: min(310px, 84vw);
    z-index: 35;
    transform: translateX(-105%);
    transition: transform 0.22s ease;
    box-shadow: 8px 0 28px rgba(0, 0, 0, 0.18);
  }
  body.nav-open .sidebar { transform: translateX(0); }
  body.nav-open .backdrop { display: block; }
  .main-wrap { padding: 20px 14px 48px; }
  .article { padding: 24px 18px 32px; border-radius: 8px; }
  .topbar { padding: 0 14px; }
  .crumb, .hide-mobile { display: none; }
  .pager { grid-template-columns: 1fr; }
  .cover-hero { grid-template-columns: 1fr; text-align: center; }
  .cover-hero img { margin: 0 auto; }
}
"""

READER_JS = """\
(() => {
  const body = document.body;
  const progress = document.querySelector('.progress span');
  const themeBtn = document.querySelector('[data-theme-toggle]');
  const menuBtn = document.querySelector('[data-menu-toggle]');
  const backdrop = document.querySelector('.backdrop');
  const filterInput = document.querySelector('[data-toc-filter]');

  if (localStorage.getItem('vllm-reader-theme') === 'dark') {
    body.classList.add('dark');
  }
  themeBtn?.addEventListener('click', () => {
    body.classList.toggle('dark');
    localStorage.setItem('vllm-reader-theme', body.classList.contains('dark') ? 'dark' : 'light');
  });

  const closeNav = () => body.classList.remove('nav-open');
  menuBtn?.addEventListener('click', () => body.classList.toggle('nav-open'));
  backdrop?.addEventListener('click', closeNav);
  document.querySelectorAll('.sidebar a').forEach((a) => a.addEventListener('click', closeNav));

  document.querySelectorAll('.article table').forEach((table) => {
    if (!table.parentElement?.classList.contains('table-wrap')) {
      const wrap = document.createElement('div');
      wrap.className = 'table-wrap';
      table.parentNode.insertBefore(wrap, table);
      wrap.appendChild(table);
    }
  });

  const updateProgress = () => {
    if (!progress) return;
    const h = document.documentElement.scrollHeight - window.innerHeight;
    progress.style.width = `${h > 0 ? Math.min(100, (window.scrollY / h) * 100) : 0}%`;
  };
  window.addEventListener('scroll', updateProgress, { passive: true });
  updateProgress();

  if (filterInput) {
    filterInput.addEventListener('input', () => {
      const q = filterInput.value.trim().toLowerCase();
      document.querySelectorAll('.sidebar .nav-item, .sidebar .nav-sub li').forEach((li) => {
        if (!q) {
          li.style.display = '';
          return;
        }
        const text = li.textContent.toLowerCase();
        li.style.display = text.includes(q) ? '' : 'none';
      });
    });
  }
})();
"""


def pandoc_json_to_html(json_path: Path) -> str:
    result = subprocess.run(
        ["pandoc", "--from=json", "--to=html5", "--wrap=none", str(json_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout


def rewrite_multipage_links(
    html: str,
    current_slug: str,
    prefix_to_slug: dict[str, str],
) -> str:
    """Rewrite #prefix--anchor internal links to target_slug.html#prefix--anchor."""

    def replace(match: re.Match[str]) -> str:
        anchor = match.group(1)
        if "--" not in anchor:
            return match.group(0)
        pref = anchor.split("--", 1)[0]
        target_slug = prefix_to_slug.get(pref)
        if not target_slug or target_slug == current_slug:
            return match.group(0)
        return f'href="{target_slug}.html#{anchor}"'

    return ANCHOR_HREF_RE.sub(replace, html)


def embed_local_images(html: str, base_dir: Path) -> str:
    """Inline local image/SVG src attributes as base64 data URIs for standalone HTML."""
    cache: dict[str, str] = {}

    def replace(match: re.Match[str]) -> str:
        before, src, after = match.groups()
        if src.startswith(("http://", "https://", "data:")):
            return match.group(0)
        if src not in cache:
            target = (base_dir / src).resolve()
            if not target.is_file():
                raise FileNotFoundError(f"missing image asset for standalone HTML: {src}")
            mime = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
            if target.suffix.lower() == ".svg":
                mime = "image/svg+xml"
            encoded = base64.b64encode(target.read_bytes()).decode("ascii")
            cache[src] = f"data:{mime};base64,{encoded}"
        return f"{before}{cache[src]}{after}"

    return IMG_SRC_RE.sub(replace, html)


def short_label(part: dict) -> str:
    slug = part["slug"]
    title = part["title"]
    if slug == "reading-guide":
        return "阅读指南"
    if slug == "terms":
        return "附录 A · 术语表"
    if slug == "notation":
        return "附录 B · 符号与记法约定"
    return title


def build_sidebar_html(
    parts: list[dict],
    *,
    current_slug: str | None,
    standalone: bool,
) -> str:
    items: list[str] = []
    for part in parts:
        slug = part["slug"]
        label = escape(short_label(part))
        h1_id = next((h["id"] for h in part["headings"] if h["level"] == 1), "")
        href = f"#{h1_id}" if standalone else f"{slug}.html"
        is_active = (not standalone) and (slug == current_slug)
        cls = "nav-item active" if is_active else "nav-item"
        sub_html = ""
        if is_active or standalone:
            sub_items = []
            max_level = 3 if is_active else 2
            for h in part["headings"]:
                if 2 <= h["level"] <= max_level:
                    sub_items.append(
                        f'<li class="level-{h["level"]}"><a href="#{escape(h["id"])}">{escape(h["text"])}</a></li>'
                    )
            if sub_items:
                sub_html = '<ul class="nav-sub">' + "".join(sub_items) + "</ul>"
        items.append(f'<li class="{cls}"><a href="{escape(href)}">{label}</a>{sub_html}</li>')
    return '<ul class="nav-list">' + "\n".join(items) + "</ul>"


def render_page(
    *,
    title: str,
    crumb: str,
    home_href: str,
    source_href: str,
    sidebar_html: str,
    article_html: str,
    pager_html: str,
    css_tag: str,
    js_tag: str,
    favicon_href: str | None,
) -> str:
    favicon_tag = f'<link rel="icon" href="{escape(favicon_href)}" type="image/svg+xml" />' if favicon_href else ""
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{escape(title)} · vLLM 源码教程</title>
  {favicon_tag}
  {css_tag}
</head>
<body>
  <div class="progress" aria-hidden="true"><span></span></div>
  <header class="topbar">
    <div class="topbar-left">
      <button class="icon-btn menu-btn" type="button" aria-label="打开目录" data-menu-toggle>☰</button>
      <a class="brand" href="{escape(home_href)}">
        <span class="brand-mark">v</span>
        <span>vLLM 源码教程</span>
      </a>
      <span class="crumb">/ {escape(crumb)}</span>
    </div>
    <div class="topbar-right">
      <a class="top-link hide-mobile" href="{escape(source_href)}" target="_blank" rel="noreferrer">本页源码 ↗</a>
      <a class="top-link top-link-primary" href="{escape(RELEASES_URL)}" target="_blank" rel="noreferrer">EPUB / PDF 下载 ↗</a>
      <button class="icon-btn" type="button" aria-label="切换深色模式" data-theme-toggle>◐</button>
    </div>
  </header>
  <div class="backdrop" aria-hidden="true"></div>
  <div class="layout">
    <aside class="sidebar" aria-label="全书目录">
      <input class="toc-filter" type="search" placeholder="筛选目录章节…" aria-label="筛选目录" data-toc-filter />
      <div class="sidebar-section-label">全书目录</div>
      {sidebar_html}
    </aside>
    <main class="main-wrap">
      <article class="article">
        {article_html}
      </article>
      {pager_html}
    </main>
  </div>
  {js_tag}
</body>
</html>
"""


def load_manifest(stage: Path) -> dict:
    manifest_path = stage / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"missing {manifest_path}; run 'python3 scripts/build_epub.py --keep-stage' first"
        )
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def build_site(stage: Path, site_dir: Path) -> None:
    manifest = load_manifest(stage)
    parts = manifest["parts"]
    reader_commit = manifest["reader_commit"]
    prefix_to_slug = {part["anchor_prefix"]: part["slug"] for part in parts}

    if site_dir.exists():
        shutil.rmtree(site_dir)
    shutil.copytree(ROOT / "docs", site_dir)

    read_dir = site_dir / "read"
    read_dir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(stage / "media", read_dir / "media")
    (read_dir / "reader.css").write_text(READER_CSS, encoding="utf-8")
    (read_dir / "reader.js").write_text(READER_JS, encoding="utf-8")

    for index, part in enumerate(parts):
        slug = part["slug"]
        raw_html = pandoc_json_to_html(stage / part["json_path"])
        body_html = rewrite_multipage_links(raw_html, slug, prefix_to_slug)
        sidebar = build_sidebar_html(parts, current_slug=slug, standalone=False)

        prev_link = ""
        if index > 0:
            prev_part = parts[index - 1]
            prev_link = (
                f'<a class="prev" href="{escape(prev_part["slug"])}.html">'
                f'<small>← 上一部分</small><strong>{escape(short_label(prev_part))}</strong></a>'
            )
        else:
            prev_link = '<a class="prev" href="../index.html"><small>← 返回首页</small><strong>《vLLM 源码教程》主页</strong></a>'

        next_link = ""
        if index + 1 < len(parts):
            next_part = parts[index + 1]
            next_link = (
                f'<a class="next" href="{escape(next_part["slug"])}.html">'
                f'<small>下一部分 →</small><strong>{escape(short_label(next_part))}</strong></a>'
            )
        else:
            next_link = (
                f'<a class="next" href="{escape(RELEASES_URL)}" target="_blank" rel="noreferrer">'
                '<small>离线阅读 →</small><strong>下载 EPUB / PDF / 离线 HTML ↗</strong></a>'
            )
        pager = f'<nav class="pager" aria-label="章节翻页">{prev_link}{next_link}</nav>'

        page_html = render_page(
            title=part["title"],
            crumb=short_label(part),
            home_href="../index.html",
            source_href=f"{READER_REPO}/blob/{reader_commit}/{part['source_path']}",
            sidebar_html=sidebar,
            article_html=body_html,
            pager_html=pager,
            css_tag='<link rel="stylesheet" href="reader.css" />',
            js_tag='<script src="reader.js"></script>',
            favicon_href="../assets/favicon.svg",
        )
        (read_dir / f"{slug}.html").write_text(page_html, encoding="utf-8")

    # Provide a clean /read/ entry redirecting to reading-guide.html.
    (read_dir / "index.html").write_text(
        '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8" />'
        '<meta http-equiv="refresh" content="0; url=reading-guide.html" />'
        '<title>vLLM 源码教程 · 在线阅读</title></head>'
        '<body><p>正在跳转到<a href="reading-guide.html">阅读指南</a>…</p></body></html>\n',
        encoding="utf-8",
    )
    print(f"Built GitHub Pages site ({len(parts)} reader pages) at {site_dir}")


def build_standalone(stage: Path, output: Path) -> None:
    manifest = load_manifest(stage)
    parts = manifest["parts"]
    source_commit = manifest.get("source_commit", "")
    short_sha = source_commit[:8] if source_commit else "unknown"

    cover_b64 = base64.b64encode((ROOT / "epub" / "cover-imagegen.png").read_bytes()).decode("ascii")
    cover_block = f"""
<section class="cover-hero">
  <img src="data:image/png;base64,{cover_b64}" alt="vLLM 源码教程封面" />
  <div>
    <h1>vLLM 源码教程（图文）</h1>
    <p>从 Transformer 推理到调度、KV Cache、PagedAttention 与多 GPU</p>
    <p class="cover-meta">作者：Hawk Wu · 上游源码基线：<code>vllm-project/vllm@{escape(short_sha)}</code> · 单文件离线 HTML 版（含全部内嵌 SVG 图示与公式）</p>
  </div>
</section>
"""

    sections: list[str] = [cover_block]
    for index, part in enumerate(parts):
        if index > 0:
            sections.append('<hr class="chapter-divider" />')
        html = pandoc_json_to_html(stage / part["json_path"])
        sections.append(embed_local_images(html, stage))

    sidebar = build_sidebar_html(parts, current_slug=None, standalone=True)
    page_html = render_page(
        title="全书单文件离线版",
        crumb=f"单文件离线 HTML · vLLM {short_sha}",
        home_href="#",
        source_href=READER_REPO,
        sidebar_html=sidebar,
        article_html="\n".join(sections),
        pager_html="",
        css_tag=f"<style>\n{READER_CSS}\n</style>",
        js_tag=f"<script>\n{READER_JS}\n</script>",
        favicon_href=None,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(page_html, encoding="utf-8")
    size_mb = output.stat().st_size / (1024 * 1024)
    print(f"Built standalone offline HTML ({size_mb:.2f} MiB) at {output}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=Path, default=ROOT / "build" / "epub-src")
    parser.add_argument("--site-dir", type=Path, default=None)
    parser.add_argument("--standalone-output", type=Path, default=None)
    args = parser.parse_args()

    stage = args.stage.resolve()
    if args.site_dir is None and args.standalone_output is None:
        args.site_dir = ROOT / "build" / "site"
        args.standalone_output = ROOT / "dist" / "vllm-source-guide.html"

    if args.site_dir is not None:
        build_site(stage, args.site_dir.resolve())
    if args.standalone_output is not None:
        build_standalone(stage, args.standalone_output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
