# vLLM 源码教程（图文）

作者：Hawk Wu · 联系邮箱：[hawk.wu525@gmail.com](mailto:hawk.wu525@gmail.com)

面向初中级程序员和软件工程类学生，具备 Python 基础即可，不要求具备大模型系统背景，系统讲解 vLLM V1 的
核心架构、源码调用链和性能优化机制。

本书不采用逐文件翻译的方式。每章都从一个可观察的问题出发，依次经过直觉模型、
最小实现、系统位置、真实源码、运行实验和设计取舍，最终让读者能够独立定位和
分析 vLLM 的新功能。

## 当前基线

- 上游仓库：`vllm-project/vllm`
- 最新 GitHub Release：`v0.35.0`（2026-12-08）。`v0.36.0` 是 2026-12-24 的 git tag，位于 `releases/v0.36.0`，与当前 `main` 已分叉，不能当作本基线的祖先。
- 上游 Python 要求：`>=3.11,<3.15`
- Commit：`0219e1a3ead00322fb63023ee511f4b0e7c22d5a`（vLLM `main`，提交日期 2026-12-25；标题 “[Docker][Snapshot] Upgrade bundled CRIU from 4.2.1 to 4.3.1 (#73534)”）
- 基线钉扎日期：2026-12-25
- 文档状态：第 01 至 10 章已有正文、图解、11 个教学程序和实验模板，均保持 `draft`
- 最近基线升级：[阅读基线 007 / main 0219e1a3](meta/source-revisions.md)（2026-12-25 全书十章同步最新源码、修正过时与错误事实，并删除已删除符号与重复叙述；未运行真实 GPU/多机实验，章节仍为 `draft`）。
- 历史复核归档：[2026-10-08 文档复核](meta/full-document-review-2026-10-08.md)、[2026-09-08 首次检查](meta/full-book-review-2026-09-08.md)与[再次复核](meta/final-source-review-2026-09-08.md)。

正式章节必须绑定自己的源码 commit。上游更新后，不得假设旧结论仍然有效。

## 全书目录

| 章 | 标题 | 目标篇幅 | 状态 |
|---|---|---:|---|
| 01 | [从 Transformer 到大模型推理](book/01-transformer-inference/) | 50 页 | draft |
| 02 | [vLLM 全景与一次请求的生命周期](book/02-vllm-architecture/) | 45 页 | draft |
| 03 | [Engine 与 EngineCore](book/03-engine-core/) | 45 页 | draft |
| 04 | [Scheduler 与 Continuous Batching](book/04-scheduler/) | 65 页 | draft |
| 05 | [KV Cache 内存管理](book/05-kv-cache/) | 75 页 | draft |
| 06 | [PagedAttention 与 Attention Backend](book/06-paged-attention/) | 65 页 | draft |
| 07 | [Executor、Worker 与 Model Runner](book/07-model-execution/) | 60 页 | draft |
| 08 | [异步执行、torch.compile 与 CUDA Graph](book/08-compile-cuda-graph/) | 45 页 | draft |
| 09 | [分布式与多 GPU 推理](book/09-distributed/) | 60 页 | draft |
| 10 | [实验、性能分析与优化](book/10-experiments/) | 50 页 | draft |

`draft` 表示章节正文、图解和无 GPU 实验已经形成，但真实 NVIDIA GPU 动态验证或独立
人工复核仍待完成；`outline` 表示源码入口已建立，正文尚在扩写。

## 对外阅读页（GitHub Pages 在线阅读）

在线阅读站：<https://cluster1900.github.io/vllm_reader/>。

- 首页源码位于 [`docs/`](docs/)，每次推送到 `main` 分支后，[`.github/workflows/pages.yml`](.github/workflows/pages.yml) 会自动从仓库 Markdown 预渲染全书 10 章、阅读指南、术语表与符号表（内置全部矢量 SVG 图示与数学公式，不依赖外部 CDN），自动部署到 GitHub Pages 的 `read/` 路径。
- 章节正文仍以仓库 Markdown 为唯一维护源，仓库中不提交生成的 SVG 或电子书二进制产物。

## 构建 EPUB、PDF 与离线 HTML

项目先将全部 Mermaid 图和 LaTeX 公式渲染为自包含矢量 SVG，再共享同一份校验过的构建阶段输出 **EPUB3**、**A4 PDF**、**单文件离线 HTML** 与 **多页在线阅读站**：

```bash
pnpm install --frozen-lockfile
python3 scripts/build_epub.py --keep-stage --workers 4
python3 scripts/build_html.py --site-dir build/site --standalone-output dist/vllm-source-guide.html
python3 scripts/build_pdf.py --output dist/vllm-source-guide.pdf
```

构建需要 Python 3、Pandoc 3.9、Node.js 22 与 Google Chrome/Chromium（若 `epub/puppeteer-config.json` 中的路径在本机不存在，构建脚本会自动探测系统 `google-chrome`/`chromium`）；构建中文 A4 PDF 还需本机安装中文字体（Linux 推荐 `fonts-noto-cjk`）。

- **EPUB3（`dist/vllm-source-guide.epub`）**：嵌入 `epub/cover-imagegen.png` 封面；构建结束自动运行 `scripts/check_epub.py`，检查容器、封面、目录和链接，并与 Markdown 逐项比对正文、表格、代码、图示与公式。
- **A4 PDF（`dist/vllm-source-guide.pdf`）**：由 Chrome/Puppeteer 基于同一套预渲染 SVG 排版输出，包含整页封面、版权/基线页、可点击目录、PDF 层级书签、页眉与页码。
- **单文件离线 HTML（`dist/vllm-source-guide.html`）**：内嵌封面与全部矢量 SVG，可直接离线双击打开浏览，支持目录筛选与深色模式。
- 预构建好的 EPUB / PDF / 离线 HTML 电子书可从 [GitHub Releases](https://github.com/cluster1900/vllm_reader/releases/latest) 直接下载（由 [`.github/workflows/release.yml`](.github/workflows/release.yml) 在推送 `v*` 标签或手动触发时自动构建并发布）。

全书还使用 `scripts/enrich_pedagogy.py` 维护教学提示。每章都包含针对目标读者的阅读
方法，每张 Mermaid 图后都有读图说明；`scripts/check_book.py` 会检查这些内容没有遗漏。

目标总篇幅约 560 页。页数是控制内容比例的估算，不是完成标准。

EPUB / PDF / HTML 的正文来源统一为 [阅读指南](book/reading-guide.md)、10 个章节、术语表与符号约定。
阅读指南不再硬编码在构建脚本中；仓库链接保留原文字，指向固定提交的 GitHub 页面，
书内链接则指向对应章节。校验器检查顺序与内容，不能只靠段落数或字数判断一致。

## 公式显示

行内公式使用 `$...$`，块公式使用独立行 `$$`，需要支持数学扩展的 Markdown 预览器。
EPUB 已嵌入排版完成的 SVG 公式，不依赖 MathML 或在线脚本。
详细规则见 [公式写作与构建约定](meta/math-format.md)。

## 推荐阅读路线

- **快速建立主干：** 01 -> 02 -> 03 -> 04 -> 05 -> 06（先读寻址与元数据）-> 07 -> 10（先读指标与实验方法）。
- **深入 GPU 执行：** 主干完成后阅读 06 -> 08。
- **进入生产部署：** 主干完成后阅读 09 -> 10。
- **源码贡献准备：** 全部章节，并完成每章的源码追踪题和实验。

详细的章节依赖、写作契约和验收标准见 [全书写作蓝图](book/README.md)。

## 项目文件

- [AGENTS.md](AGENTS.md)：人类与 AI agent 的源码研究和写作规范。
- [全书写作蓝图](book/README.md)：章节关系、统一结构和阅读路线。
- [写作路线图](meta/roadmap.md)：各章进度和里程碑。
- [源码版本记录](meta/source-revisions.md)：所有研究基线。
- [章节源码映射](meta/chapter-source-map.md)：十章与当前实现的关键符号对应关系。
- [术语表](glossary/terms.md)：跨章节统一使用的术语定义。
- [符号与记法约定](glossary/notation.md)：全书公式符号表、改名对照与公式讲解模板。

## 结构校验

```bash
python3 scripts/check_book.py
```

该命令检查十章文件、frontmatter、内部链接、Markdown 代码围栏，以及
`meta/chapter-source-map.json` 中的源码路径、关键符号和上游 commit；函数与类引用通过 AST 核对完整定义。它不替代对
控制流、边界条件和实验结果的人工复核。

