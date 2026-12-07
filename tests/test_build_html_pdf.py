import json
import shutil
import tempfile
import unittest
from pathlib import Path

from scripts.build_html import (
    build_site,
    build_standalone,
    embed_local_images,
    rewrite_multipage_links,
)
from scripts.build_pdf import write_print_html


def _sample_pandoc_doc(heading_id: str, heading_text: str, link_href: str, img_src: str) -> dict:
    return {
        "pandoc-api-version": [1, 23, 1],
        "meta": {},
        "blocks": [
            {
                "t": "Header",
                "c": [1, [heading_id, [], []], [{"t": "Str", "c": heading_text}]],
            },
            {
                "t": "Para",
                "c": [
                    {"t": "Str", "c": "见"},
                    {
                        "t": "Link",
                        "c": [
                            ["", [], []],
                            [{"t": "Str", "c": "下一章"}],
                            [link_href, ""],
                        ],
                    },
                ],
            },
            {
                "t": "Para",
                "c": [
                    {
                        "t": "Image",
                        "c": [
                            ["", ["diagram"], []],
                            [{"t": "Str", "c": "图"}],
                            [img_src, ""],
                        ],
                    }
                ],
            },
        ],
    }


class BuildHtmlPdfTests(unittest.TestCase):
    def test_rewrite_multipage_links_targets_other_chapters_only(self):
        mapping = {
            "chapter-01-a": "01-a",
            "chapter-02-b": "02-b",
        }
        html = (
            '<a href="#chapter-01-a--sec1">same</a> '
            '<a href="#chapter-02-b--sec2">other</a> '
            '<a href="#plain">plain</a>'
        )
        rewritten = rewrite_multipage_links(html, "01-a", mapping)
        self.assertIn('href="#chapter-01-a--sec1"', rewritten)
        self.assertIn('href="02-b.html#chapter-02-b--sec2"', rewritten)
        self.assertIn('href="#plain"', rewritten)

    def test_embed_local_images_inlines_svg_as_data_uri(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            svg_path = base / "media" / "demo.svg"
            svg_path.parent.mkdir(parents=True)
            svg_path.write_text("<svg xmlns='http://www.w3.org/2000/svg'></svg>", encoding="utf-8")
            html = '<img class="diagram" src="media/demo.svg" alt="x" /><img src="https://example.com/a.png" />'
            embedded = embed_local_images(html, base)
            self.assertIn('src="data:image/svg+xml;base64,', embedded)
            self.assertIn('src="https://example.com/a.png"', embedded)

    @unittest.skipUnless(shutil.which("pandoc"), "pandoc is required")
    def test_build_site_standalone_and_print_html(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            stage = tmp_path / "stage"
            (stage / "media" / "demo").mkdir(parents=True)
            (stage / "media" / "demo" / "fig.svg").write_text(
                '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"></svg>',
                encoding="utf-8",
            )
            (stage / "chapters").mkdir(parents=True)

            doc1 = _sample_pandoc_doc("reading-guide--top", "阅读指南", "#chapter-01-demo--top", "media/demo/fig.svg")
            doc2 = _sample_pandoc_doc("chapter-01-demo--top", "第 01 章", "#reading-guide--top", "media/demo/fig.svg")
            (stage / "chapters" / "00-reading-guide.json").write_text(json.dumps(doc1), encoding="utf-8")
            (stage / "chapters" / "01-01-demo.json").write_text(json.dumps(doc2), encoding="utf-8")
            manifest = {
                "reader_commit": "a" * 40,
                "source_commit": "04493a58325153c58b373ef0546ddc87a6ef036a",
                "parts": [
                    {
                        "index": 0,
                        "slug": "reading-guide",
                        "title": "阅读指南",
                        "source_path": "book/reading-guide.md",
                        "anchor_prefix": "reading-guide",
                        "json_path": "chapters/00-reading-guide.json",
                        "headings": [{"level": 1, "id": "reading-guide--top", "text": "阅读指南"}],
                    },
                    {
                        "index": 1,
                        "slug": "01-demo",
                        "title": "第 01 章",
                        "source_path": "book/01-demo/README.md",
                        "anchor_prefix": "chapter-01-demo",
                        "json_path": "chapters/01-01-demo.json",
                        "headings": [{"level": 1, "id": "chapter-01-demo--top", "text": "第 01 章"}],
                    },
                ],
            }
            (stage / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            site_dir = tmp_path / "site"
            build_site(stage, site_dir)
            self.assertTrue((site_dir / "index.html").is_file())
            self.assertTrue((site_dir / "read" / "reading-guide.html").is_file())
            self.assertTrue((site_dir / "read" / "01-demo.html").is_file())
            self.assertIn(
                'href="01-demo.html#chapter-01-demo--top"',
                (site_dir / "read" / "reading-guide.html").read_text(encoding="utf-8"),
            )

            standalone = tmp_path / "book.html"
            build_standalone(stage, standalone)
            standalone_text = standalone.read_text(encoding="utf-8")
            self.assertIn("data:image/svg+xml;base64,", standalone_text)
            self.assertIn("data:image/png;base64,", standalone_text)
            self.assertNotIn('src="media/', standalone_text)

            print_html = tmp_path / "print.html"
            write_print_html(stage, print_html)
            print_text = print_html.read_text(encoding="utf-8")
            self.assertIn("cover-page", print_text)
            self.assertIn("toc-page", print_text)
            self.assertIn("04493a58", print_text)


if __name__ == "__main__":
    unittest.main()
