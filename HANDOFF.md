# 支线客栈维护接手文档

核对日期：2026-10-19。本文描述当前实现；接手时先检查远端最新提交和实际 Pages 设置。

## 1. 先看这几条

- 正式网站：**https://sideinn.ink/**，由 GitHub Pages 免费托管。
- 正式站仓库：**https://github.com/pyq623/sideinn**。`main` 分支根目录就是发布目录，推送到 `main` 会触发上线。
- 基础、工程和面试资料源码：**https://github.com/pyq623/ai-study-notes**。修改这些资料要先改这个仓库，再构建、导入正式站。
- **两个仓库不会自动同步。** 只更新资料仓库，不会更新 `sideinn.ink`；只改正式站的 `study/*.html`，下次导入又会被覆盖。
- 普通改文字、改页面不需要修改域名、DNS、证书或购买服务器。
- 网站里的“编辑笔记”仅保存浏览器草稿，不能更新公开内容。

## 2. 源码在哪，应该改哪里

建议在一个工作目录里并排克隆两个仓库。以下命令仅用于首次建立工作目录；已有 checkout 时先检查 `git status` 和远端，不要覆盖现有工作。

```sh
git clone https://github.com/pyq623/sideinn.git sideinn
git clone https://github.com/pyq623/ai-study-notes.git ai-study-notes
```

两个仓库都公开可读；推送需要有对应权限的 GitHub 账号。不要在源码、文档或命令输出里保存访问令牌。

### 正式站仓库 `sideinn`

| 要修改的内容 | 文件或目录 |
| --- | --- |
| Hot100 目录、逐题正文、图片与复习标记 | `hot100/`；从用户 DOCX 用 `scripts/import-hot100.py` 导入，生成内容不手改；来源摘要见 `hot100/import-source.json` |
| Attention 手写代码目录、阅读页与下载源码 | `attention/`；用 `scripts/import-attention.py` 从原笔记导入，来源与 SHA-256 见 `attention/import-source.json` |
| 首页文案、结构、资源版本参数 | `index.html` |
| 首页分类、搜索、卡片渲染 | `home.js` |
| 首页布局和卡片封面 | `home.css` |
| 首页目录数据：标题、分类、标签、简介、入口、更新时间 | `assets/notebook.json` |
| 全站阅读器共用颜色变量 | `theme.css` |
| 面试、笔试及工程笔记的本站阅读器外观与目录交互 | `study-reader.css`、`study-reader.js`；由导入器注入，保留上游练习逻辑 |
| 研究笔记阅读器布局 | `styles.css` |
| 研究笔记渲染、搜索、目录、下载、草稿 | `app.js`、`paragraph-core.js` |
| RSI 正文 | `notes.md` |
| 推理基础设施正文 | `inference-infra.md` |
| 研究笔记的页面壳、元信息与数据源配置 | `notes/rsi.html`、`notes/inference-infra.html`、`notes/occamy.html` |
| SAO / CompactionRL 正文、公式与配图 | `sao.md` / `compactionrl.md`、`assets/*-formulas.json`、`assets/sao-figures/` / `assets/compactionrl-figures/`；阅读页为 `notes/sao.html` / `notes/compactionrl.html` |
| Occamy 专题正文、公式与配图 | `occamy.md`、`assets/occamy-formulas.json`、`assets/occamy-figures/` |
| RSI / 推理笔记的编号公式与窄屏版本 | `assets/formulas.json` / `assets/infra-formulas.json` |
| 图示 | `assets/diagrams/`、`assets/infra-diagrams/` |
| 已导入的学习、工程、面试页面 | `study/`，属于生成结果 |
| 将资料导入并适配到本站的逻辑 | `scripts/import-study.py` |
| 当前导入的上游提交 | `study/import-source.json` |
| 域名与静态托管标记 | `CNAME`、`.nojekyll` |

这是普通 HTML/CSS/JavaScript 静态网站，正式站根目录没有 `package.json`，不需要 `npm install` 或前端构建。Marked 和 MathJax 随站点放在 `assets/vendor/`。

`study/` 保留上游 `study/assets/course.css`、预渲染 KaTeX 和练习脚本；导入器在其后加载本站 `theme.css`、`study-reader.css`、`study-reader.js`，统一纸面布局、侧栏、配色和手机目录。研究笔记布局仍由 `styles.css` 控制。修改本站外观优先调整阅读器适配层，不手工修改生成页面。

### 资料源码仓库 `ai-study-notes`

| 要修改的内容 | 文件或目录 |
| --- | --- |
| 机器学习、线代、概率、神经网络、Infra、数据结构、计算机系统、强化学习 | `content/unit-1.md` 至 `content/unit-8.md` |
| Agent 与工程实践 | `content/engineering.md` |
| 基础 / 强化学习 / 工程练习 | `content/foundation-questions.json`、`content/rl-questions.json`、`content/engineering-questions.json` |
| 面试讲义、60 道题、20 道口述追问与来源 | `content/interview-course.json` |
| 面经整理 | `content/interview-research.html` |
| 工程资料来源、关于与许可说明 | `content/engineering-sources.json`、`content/about.md` |
| 页面结构、目录、跨章链接、存储键配置 | `scripts/build.py` |
| 面试页面和打印总册生成 | `scripts/interviews.py` |
| 共用题卡及答案 HTML | `scripts/question_rendering.py` |
| 学习与面试页面样式 | `assets/course.css` |
| 基础练习 / 面试练习交互 | `assets/quiz.js` / `assets/interview-quiz.js` |
| 答题记录兼容、搜索、旧锚点迁移 | `assets/records.js`、`assets/site.js`、`assets/legacy-links.js` |
| 验证 | `tests/` |
| 构建产物 | `docs/`，被 Git 忽略，不是手工维护的源码 |
| 旧网址的自动构建发布 | `.github/workflows/pages.yml` |

## 3. 常用维护流程

### A. 修改首页或两篇研究笔记

1. 在 `sideinn` 中检查工作区、分支和最新远端，保留已有未提交修改。
2. 按上表编辑对应文件。正文、阅读页标题/日期、首页简介和统计需要保持一致。
3. 修改公式时，同步相应 JSON 中的 `number`、`wide`、`narrow`。渲染器通过去空白后的公式文本匹配目录；正文 LaTeX 与 `wide` 不一致会失去编号和窄屏替换。
4. 改动 CSS/JS 后，更新引用它们的 HTML 中的 `?v=...` 参数，减少浏览器继续使用旧资源的情况。
5. 本地预览、检查受影响功能，然后按照第 5 节发布。

新增研究笔记时，复制现有 `notes/*.html` 页面壳，配置唯一的 `data-note-id`、`data-note-source`、`data-formula-source` 和下载文件名，并在 `assets/notebook.json` 增加入口。不要复用其他笔记的 ID，以免浏览器草稿冲突。

首页每条目录数据需要 `id`、`href`、`title`、`english`、`category`、`tags`、`summary`、`updated`。统计可以使用 `chapters/formulas/references`，或使用集合型条目的 `details`；封面和按钮可配置 `coverLabel`、`coverFooter`、`readLabel`。检查手机宽度下长封面文字是否被截断。

### B. 修改面试、笔试或工程资料

先在 `ai-study-notes` 修改源码，再把生成的静态页面导入 `sideinn`。

源码仓库要求 Python 3.11+、Node.js 20+。首次准备环境，在 `ai-study-notes` 根目录运行：

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
npm ci --ignore-scripts
```

每次修改后的流程：

1. 编辑源码，运行 `npm run build` 和 `npm test`，处理实际失败。
2. 检查并提交上游源码改动；将构建来源落实为可追溯的提交。若通过 PR 合并，切换到合并后的提交并重新构建。
3. 在来源 checkout 干净、构建内容与 HEAD 一致时执行导入。脚本只记录 `git rev-parse HEAD`，不会识别未提交源码或检查构建是否过期。
4. 在 `sideinn` 根目录执行以下命令；路径按实际目录调整：

```sh
python3 scripts/import-study.py ../ai-study-notes
```

5. 检查 `study/import-source.json` 的提交号，检查 `git diff`。如题数、章节、简介有变化，同步 `assets/notebook.json` 和相关说明。
6. 在正式站的本地预览中验证，再提交并发布正式站仓库。

上游 `main` 的推送会发布原来的 `https://pyq623.github.io/ai-study-notes/`；正式站的 `main` 推送才会发布 `https://sideinn.ink/`。修改两个站点时，应记录两个仓库对应的提交。

导入器保留题目、题号、图示、公式和练习逻辑，调整站名、阅读器布局、章节侧栏、返回首页导航、页脚说明及旧 404 基础路径。本站专用适配应写进导入器，避免手工改 `study/` 后丢失。

**导入器的现有限制：**

- 使用目录覆盖复制，不会清理上游已删除的旧文件。删除/改名章节时，要核对并显式删除对应的废弃生成文件和入口。
- 不会自动构建或运行测试，也不会提交、推送或更新首页统计。
- 如果上游页面壳改变，可能报 `Source navigation changed`。此时核对模板并更新导入器，不要直接忽略错误。
- 不是原子操作，失败时可能已经写入部分文件。修正后完整重跑并检查差异，不要发布半成品。

## 4. 验证与本地预览

在 `sideinn` 根目录启动：

```sh
python3 -m http.server 8000 --bind 127.0.0.1
```

打开 `http://127.0.0.1:8000/`。使用 HTTP 预览；双击 HTML 的 `file://` 方式不能代表真实运行情况。结束后停止自己启动的服务。

根据改动范围验证，不必每次重跑所有检查：

- 首页：分类筛选、搜索、空结果恢复、所有卡片链接。
- 研究笔记：正文加载、目录锚点、公式和图片、搜索、手机目录、Markdown 下载；修改编辑器时验证草稿刷新恢复。
- 学习和面试：选择答案与把握程度、正确/错误判分、解析、重做、错题筛选、刷新后记录、JSON 导出。
- 面试专属：口述笔记保存、只看习题、打印总册、跨章与来源链接。
- 页面变动至少检查 390px 手机宽度和桌面宽度；卡片封面另看 520px 左右的中间布局。长公式和表格应在容器内滚动。
- 检查浏览器脚本错误、资源 404、站内链接和锚点。不要只凭“首页能打开”判断全部完成。
- 使用独立测试浏览器或新的测试上下文，不覆盖用户自己的答题记录。支持练习预览记录的页面可用 `?preview=1` 隔离练习数据。

基础静态检查，在 `sideinn` 中运行：

```sh
node --check home.js
node --check app.js
python3 -m json.tool assets/notebook.json > /dev/null
git diff --check
```

涉及资料源码时，在 `ai-study-notes` 激活虚拟环境后运行：

```sh
npm run build
npm test
```

`sideinn` 当前没有提交通用浏览器自动化测试套件。迁移时使用的临时本机 QA 脚本不属于仓库依赖，接手 agent 应使用自己环境中可用的浏览器工具执行上述检查。

2026-10-19 的验证基线：首页 4 个入口；原研究笔记 18 + 35 个编号公式；学习练习 208 道，面试练习 60 道，口述追问 20 道。资料目录有 21 个正常 HTML 页面和 1 个 404 页面。该次上游验证通过 33 个 Python 测试和 5 个 Node 测试，且完成手机与桌面交互检查。内容增长后应更新基线，不应为了凑旧数量删题。

## 5. 发布、确认与回退

接手先运行 `git status --short`、`git remote -v`，确认当前仓库和已有改动。需要新分支时使用 `codex/` 前缀；是否直接推送 `main` 或走 PR，按用户当次授权和仓库实际保护规则执行。

提交前查看差异，明确选择要提交的文件。上级工作目录可能有其他私人项目，不能把整个工作目录一起提交。

当前正式站设置：

| 配置 | 值 |
| --- | --- |
| Pages 发布方式 | Deploy from a branch（API `build_type: legacy`） |
| 分支 / 目录 | `main` / `/` |
| 自定义域名 | `sideinn.ink` |
| HTTPS 强制 | 已开启 |
| 静态处理标记 | 根目录 `.nojekyll` |

推送或合并到 `main` 后，在 [Actions](https://github.com/pyq623/sideinn/actions) 等待 **该提交** 的 `pages-build-deployment` 成功。可以使用：

```sh
gh run list --repo pyq623/sideinn --limit 5 --json databaseId,headSha,status,conclusion,url
gh api repos/pyq623/sideinn/pages
```

根据列表确认正确的 run ID，再用 `gh run watch RUN_ID --repo pyq623/sideinn --exit-status` 等待。不要将上一条成功任务当成本次成功。

发布后访问正式域名的首页和实际修改页面，核对新内容、关键资源及交互。若仍显示旧版，先确认提交和部署，再检查浏览器/CDN缓存；不要因此修改 DNS。报告已完成的验证，以及无法从当前环境判断的事项。

回退时优先对明确的错误提交执行 `git revert`，生成新的回退提交，再正常发布；不要使用强推覆盖他人的历史。若改动跨两个仓库，分别判断需要回退的源码和生成内容，保留可追溯关系。

## 6. 域名、费用与访问边界

域名由用户在阿里云管理，托管在 GitHub Pages。当前阿里云根域名 `@` 的 A 记录为：

```text
185.199.108.153
185.199.109.153
185.199.110.153
185.199.111.153
```

TTL 为 10 分钟；`CNAME` 文件只有 `sideinn.ink`。HTTPS 由 GitHub Pages 管理，无需自己上传证书。正常内容维护无需登录阿里云控制台。

旧平台留下的 `_cf-custom-hostname`、`_openai-site-verification` TXT 记录在本次迁移中保留了。不要将历史 Cloudflare IP 当成当前发布地址恢复，也不要顺手清理不属于本次任务的 DNS。

当前无需新增托管费用；域名续费仍由用户负责。主站仓库公开，禁止把私有笔记、聊天、浏览器记录、数据库备份、凭据或其他私人工作区材料放进发布目录。

用户曾确认原 GitHub Pages 地址在其大陆手机网络上可直连；这不代表所有地区、运营商和时间都稳定。代理环境或境外环境的成功不能证明大陆手机直连成功。访问问题应先区分具体网络错误、DNS、HTTPS、404 和页面脚本错误，再定位。

## 7. 数据、兼容和历史系统

- 网站没有账号同步和数据库后端。研究笔记草稿、答题、口述内容保存在 `localStorage`，仅属于当前浏览器与域名。
- 更换域名、设备或清理浏览器后，记录不会自动转移。练习支持导出 JSON，当前没有导入功能；不要承诺导出文件能一键恢复。
- 不要随意更改题号、章节锚点、`data-note-id` 或存储键。源码 `scripts/build.py` 中工程专题内部 ID 为 8，新展示单元 8 的内部 ID 为 9；工程专题保留历史 `unit-6-v2` 存储键。这些并非可随手统一的命名错误。
- 面试题保留 `AR1-01` 至 `AR5-12` 的题号，以及 `accio-agentic-rl-v1-u1` 至 `u5` 的存储键。
- 原 OpenAI Sites 项目和旧评论数据库属于历史系统，未包含在当前公开仓库里。它们不是 `sideinn.ink` 的当前发布源。当前站点显示“在线评论暂未开放”；不要通过重新发布旧平台来更新本网站。
- `study/` 的许可与来源文件、KaTeX 许可，以及根目录第三方资源许可需要保留。不同区域的许可不应相互扩大适用范围。

## 8. 可直接交给下一位 agent 的任务说明

> 请维护 https://sideinn.ink/。先阅读主仓库 https://github.com/pyq623/sideinn 中的 AGENTS.md 和 HANDOFF.md，并检查当前分支、远端与未提交改动。首页及研究笔记直接在 sideinn 修改；面试、基础和工程资料请在 https://github.com/pyq623/ai-study-notes 修改源码，构建与测试通过后，用主仓库 scripts/import-study.py 导入。保留题号、存储兼容和来源许可，不要把生成页面当成长期编辑源。根据本次需求完成手机/桌面验证，并在授权范围内发布，核对该提交的部署和正式网址。无需为普通页面修改更改 DNS、证书或购买服务。最后报告修改位置、两个仓库涉及的提交、验证结果及尚存限制。

本次接手基准：合并资料的正式站提交 `5a8ff524096fb9f63cfb4787ffe02ef2ac641fa1`；对应资料源码提交 `01a64eaaf5d6839c46edc5d02ffc4b8f75dc4efb`。以后以远端最新状态和 `study/import-source.json` 为准。

### Hot100 导入与核对

2026-10-21 本地新增独立「算法与 Hot100」分类。原手册正文为 95 道编号题 + 1 道补充题，共 96 道题，另有 4 篇技巧总结；不是额外补写 100 道题。导入器跳过旧纸面目录，使用唯一 LeetCode 题号建立逐题页面，保留 68 张图片（72 次引用）、代码换行缩进和表格。更新时运行 `python scripts/import-hot100.py /path/to/Hot100算法题复习手册.docx`（依赖 lxml、Pillow），核对内容数量与内链，再检查首页分类、搜索、手机排版和复习标记持久化。复习记录使用独立键 `sideinn:hot100:review:v1`。首页以独立分类展示；正式入口为 `/hot100/`。


### DeepInfer 笔记与连续演示（2026-10-23）

- 首页入口在 `assets/notebook.json`；正文 `deepinfer.md`，阅读页 `notes/deepinfer.html`，公式 `assets/deepinfer-formulas.json`，样式 `assets/deepinfer.css`。沿用 Occamy 阅读器，独立草稿键 `study-notes-draft-v1-deepinfer`。共 13 章、42 小节、10 组公式、8 张官图和 5 张教学图。
- 图片与出处在 `assets/deepinfer-figures/`，官图来源、图号、哈希和许可见 `official-sources.json`。CED 图的数学符号为 MathJax SVG 路径；源文件 `ced-math.json`，生成器 `scripts/build-deepinfer-ced.py`。
- 第 3.1 / 3.4 / 4.1 节链接到 `notes/deepinfer-walkthrough.html`。23 页、4 节连续动画支持手动上一页/下一页、自动放映/暂停、速度、进度、章节跳转和放大。数值附录保留在 `notes/deepinfer-walkthrough-details.html`。
- 演示源码在 `assets/deepinfer-walkthrough/`：`model.mjs` 为唯一数值来源，`movie.mjs` / `movie.css` 为动画，`view.mjs` / `walkthrough.css` 为数值附录，维护说明见该目录 README。它使用人工 6 层二维模型，不是训练过的 DeepSeek 权重；第 9 token 由外部指定，短后缀重放明确标为近似。
- 机制依据 DeepSeek-V4.1-Flash 论文 `2609.19969v1`、DSpark `2607.05147v1`、官方部署文章及 DeepInfer 固定提交 `9bd9cf243fc53ef9afbf8f04d391d989117d6ab9` 的源码与 Q&A。未找到以该框架为题的独立原论文，勿与同名项目混淆。
- 维护后运行 `node scripts/check-deepinfer-walkthrough.mjs`，检查全长重放、截断误差传播、前缀缓存保留、增量 decode、因果性、索引复用和权重归一化；同时检查桌面/手机页面、全部 23 页、公式、手动/自动/暂停、正文图与首页入口。
- 本次按用户授权发布 DeepInfer 专题及首页入口；其他本地 Hot100、注意力代码和首页草稿不属于此发布范围。

2026-10-23 用户确认发布动画阅读改进：控制栏移到讲解上方，补齐 CED 两路和 Top-k 选择说明，主放映收敛为 4 节 23 页。第四节同时展示前缀 1–8 全局缓存全部复用、位置 1–5 不重算和尾部 6–8 重放恢复局部 KV；旧 #replay 跳转到该节。详细维护说明见 assets/deepinfer-walkthrough/README.md。

### DSpark 调度与验证动画（2026-10-23）

- 页面 `notes/deepinfer-dspark.html` 共 4 节、23 页：生成草稿、计算调度、目标验证、交付与下一轮。支持手动翻页、自动放映/暂停、速度、进度和章节跳转；草稿流程图支持放大。
- 源码在 `assets/deepinfer-dspark/`：`model.mjs` 为教学数值来源，`player.mjs` / `player.css` 为放映内容与样式，`draft-diagram.mjs` 绘制并行骨干与轻量顺序头流程。概率、随机数、耗时均为人工教学设定，没有运行真实模型或 GPU 性能测试。
- 每枚草稿分别显示调度估计 `c` 与前缀存活率 `a`，验证时显示目标/草稿概率 `p` / `q` 和接受概率。`R` 是请求数，`B` 是本轮目标前向的 query token 总数，不能与名为 B 的请求混淆；未调度草稿不填造验证概率。
- 正文 `deepinfer.md` 第 3、5 章分别用醒目卡片链接 CED 与 DSpark 动画，第 6 章链接 DSpark 的 `#schedule`；卡片样式在 `assets/deepinfer.css`。本次范围是 DSpark 动画及这些正文入口。
- 修改后运行 `node scripts/check-deepinfer-dspark.mjs`，核对预算最优值、连续前缀分配、接受/拒绝、Markov 修正、残差归一化和目标分布一致性；涉及 CED 时另跑 `node scripts/check-deepinfer-walkthrough.mjs`。浏览器检查桌面/手机全部 23 页、公式、流程图放大、手动/自动/暂停、章节跳转与正文入口。
- 当前发布分支已完成数值检查及桌面/手机全页验证；正式上线仍需合并后按第 5 节核对对应部署与正式页面。

### Attention 手写代码（2026-10-26）

- 入口 `attention/index.html`，阅读页为 `mha.html`、`mqa.html`、`gqa.html`、`mla.html`；四份原始 Python 文件位于 `attention/code/`，首页入口由 `assets/notebook.json` 配置。页面支持代码高亮、复制、下载、最小调用及实现间导航。
- 原笔记目录为 `Formulaic/content/docs/pyq-interview/2-attention-handwrite`。在本站根目录运行 `python3 scripts/import-attention.py /path/to/2-attention-handwrite`，只需 Python 标准库；运行页面示例另需 PyTorch。修改原始 `.py` 后重新导入，保持空白、缩进、注释和换行，不手改生成页面或格式化下载源码。
- 模板与说明在 `scripts/import-attention.py`，专题样式与复制逻辑在 `attention/attention.css`、`attention/attention.js`。页面还依赖已跟踪的 `theme.css`、`hot100/hot100.css` 和站点 logo；改动共用样式时同时检查 Attention 与 Hot100。
- 每次导入检查 `attention/import-source.json`，确认原文件、下载文件的 SHA-256 一致，页面完整代码的文本及剪贴板内容与原文件一致。当前四份源码的哈希如下；源码有授权修改时同步更新清单及下表。

| 文件 | SHA-256 |
| --- | --- |
| `mha_practice.py` | `10c46b0488d5f13077eafa15ea160aa2b6d212aa0e8608e4b4e07f4a5ec76148` |
| `mqa_practice.py` | `611a88b49d06fc1f03f2c1464d985058c24f47d1852b75f7ba5f27e6e12ed512` |
| `gqa_practice.py` | `588d60a1e2127ed68b8a9223357b360638971713205ba7845fd5fb8c7388a357` |
| `mla_handwrite.py` | `246cb57148cc522068183a5c1913f99b49e3d3e680dfc5ca133e7603c66875a7` |

- 验证目录和四个阅读页在 1440、520、390px 下的导航、代码横向滚动、复制及剪贴板回退、`.py` 下载，并检查首页分类和搜索。运行四个最小调用，核对输出形状 `[2, 5, 16]`、有限值、因果遮罩和 key padding mask；每个 query 必须至少有一个可见 key。
- 本次发布前已完成导入复现、源码/页面/复制/下载一致性和上述浏览器检查，四个示例及遮罩检查在 PyTorch 2.8 环境通过。范围限 Attention 页面及首页入口；正式上线仍需按第 5 节核对合并提交的部署和正式页面。

### 2026-10-27 · AI Infra 手撕专项

- 入口 `/study/coding-practice.html`，专题 `/study/coding-ai-infra.html`，首页增加对应卡片。11 道 Python/PyTorch 题，5 道必练，支持搜索、优先级/状态筛选、草稿、自测、参考代码复制下载与 JSON 导出。网页不执行代码、不自动判题。
- 源码位于 ai-study-notes 的 `content/coding/`、`scripts/coding_practice.py` 与 `assets/coding-*`，按现有导入流程维护。保留 AI-01、AI-03 至 AI-12 的题号，不因删除或排序而重编号。
- 复习记录使用当前域名 localStorage 的 `sideinn:coding:ai-infra:v1`；`?preview=1` 隔离验证数据。本地预览记录不会自动迁移到正式域名。
- 公开内容仅使用通用岗位与题型名称。所有有对应原笔记的 8 道题均保留原版解法、变量与注释：MHA/MQA/GQA、LRU、不同路径、最小路径和、两道字符串题；Hot100 无状态方法仅转换为普通函数，必要时补充类型导入。稳定与 Online Softmax 相邻，附张量维度和缩放解释。
- 构建网站不需要 PyTorch；运行 Attention 和张量 Softmax 示例需另行安装。上游 `npm test` 会在已安装 PyTorch 时运行 `tests/test_coding_torch.py` 的数值测试，未安装时明确跳过该组测试。

### 2026-10-27 · 原版答案校正

- 上游 PR #8 恢复已有笔记的原实现；不同路径与最小路径和使用原二维 DP，Attention 每个 query 至少有一个可见 key，LRU capacity 为正整数。不要为扩展题目边界而改写用户熟悉的解法。
- 上游 `content/coding/original-solutions.json` 保存 8 份答案的来源与校验值；修改原答案需根据用户要求核对原笔记。保留题号与存储键。
- 上游构建、41 项 Python 测试、14 项 Node 测试通过；另外 6 项 PyTorch 数值测试全部通过。页面代码与下载文件均核对原版一致。

### 2026-10-30：发布 DeepSeek-V4.1-Flash 专题
- 新增13章笔记、原论文图与公式、22步架构动画，附Single-Pass mHC、Engram、CSA2、候选池4篇图解。架构动画含独立滚动说明栏、四套global KV示意及DeepInfer关联入口。
- 发布范围包含V4.1首页卡片及DeepInfer动画ced-output/tail锚点，不包含并行修改的Hot100和RL专题。静态资源已生成，无需线上构建依赖。
- 维护源为v41-flash.md、assets/v41-architecture/及其SVG模板；基础验证使用scripts/check-v41-architecture.mjs。

### 2026-11-02：发布训练推理数值一致性与低精度 RL 笔记
- 正文 `rl-infra-numerics.md`，阅读页 `notes/rl-infra-numerics.html`；公式目录 `assets/rl-infra-numerics-formulas.json`，图片、结果与固定源码来源清单在 `assets/rl-infra-numerics/`。
- `python3 scripts/rl-infra-numerics-lab.py` 运行五组标准库 CPU 教学实验，重新生成 results.json 与 moe-results.svg；不代表 GPU 性能或大模型收敛复现。
- 首页新增本篇入口；其他 RL 大纲及 Hot100 改动仍保留本地。尚未发布的相邻篇导航改为返回笔记目录，避免公开死链。
- 发布检查：五组 CPU 实验通过且输出与原稿一致；14 组编号公式逐项匹配，另有 1 条未编号推导；本地依赖完整。1280/390px 完整渲染无 MathJax 错误，长行内公式在手机端局部滚动，避免整页横向溢出。

### 2026-11-17：发布模型架构专栏
- 新增 `model-architecture/` 专栏，包含 Qwen3.6-35B-A3B、Qwen3-30B-A3B、Qwen3-8B、Ling-2.6-flash（Bailing v2.5）四款模型；首页新增四个模型架构入口。
- 每款包含两版可缩放 SVG 图、SVG / PNG 导出、官方来源；英文模块名与中文解释中的专有名词保持一致。
- 构建、来源与语言规范见 `model-architecture/README.txt`。本次只发布模型架构及其首页入口，不包含其他本地笔记或私人稿。
- 发布验证：三组构建结果可复现；8 张 SVG、5 个 HTML 页面、61 个本地依赖/链接和 JS 语法检查通过。四款页面的切换、键盘、缩放、桌面/390px 布局正常；两套查看器的 SVG/PNG 导出成功；首页模型架构筛选为 4 项。

### 2026-11-17：发布 HRG 通用准备专栏（2026-11-26 起改为私密）
- 入口 `study/accio-hrg.html`，下载稿 `study/accio-hrg.md`；首页与学习总览提供入口，保留 Q01–Q18 锚点。
- 内容来自上游 `content/accio-hrg.md`，采用通用模板与公开来源，不包含候选人的个人履历或面试安排。通过上游构建和本站导入器维护，禁止手改生成正文。
- 发布构建必须使用上游默认公开源，不设置 `HRG_LOCAL_SOURCE`。本地稿的 noindex 标记不是访问控制，不得把本地覆盖构建用于部署。
- 本次检查包含上游测试、默认构建覆盖本地稿的隔离回归测试，以及公开正文、下载稿、入口与新增提交的隐私检查。

### 2026-11-17：Qwen4 架构预览
- 新增 `model-architecture/qwen4-preview/`，两版基于官方 Figure 1 的可编辑 SVG 与阅读页；对应 Qwen3.8-Flash-Next，不是 Qwen4-Max。
- 改进版单列首组 4 层、后续 11 组，标明 48 层编号、N-gram Embedding Layer 仅在第 2 层接入、四条 Expanded Residual 分支以及 GR Read 内含归一化。
- 构建 `python3 model-architecture/build-qwen4.py`；快照与来源在模型目录。专栏与首页增加第 5 个模型入口。


## 2026-11-20 多工作区公开内容汇总

以最新 main 为基线汇总原工作区遗留内容：Hot100 补充与勘误、AdaVDR、RL Infra 路线及六个专题入口、配图与来源清单。Hot100 保留 DOCX 与 supplements 两层来源，生成结果为 97 道题和 5 篇技巧总结；RL Infra 明确区分完整正文、部分正文和待写大纲。构建命令与来源位置见 README。

本次核对了原工作区及四个已有发布 worktree；后四者无未提交改动。已上线的模型架构、HRG 通用版和 DeepInfer CED 视频保持不变。原工作区私人 HRG 稿、旧 study 样式与导入清单、私人维护记录不纳入此次发布。早期首页插图资源一并保存，当前首页继续使用现有设计。

### 2026-11-26：私密笔记

首页「私密笔记」打开静态解锁页。浏览器使用密码解密一个固定大小的加密包，公开文件只包含通用界面、解锁代码和密文。先在本机从仓库外的私密原稿生成并验证 `private/archive.bin`，然后只提交密文。私密标题、目录、正文、下载稿和密码均不得出现在公开文件中。两个公开仓库和公开构建产物均不得加入这些文件。变更后检查未登录访问和正文直链，另确认两个公开站点的旧网页与下载稿均不再提供内容。

### 2026-11-30：SWE-OPD 论文笔记（本地新增）

- 正文 `swe-opd.md`，阅读页 `notes/swe-opd.html`，公式 `assets/swe-opd-formulas.json`；7 章、9 组公式、6 张论文原图与 2 张教学图，首页归入「Agent 与后训练」。独立草稿键为 `study-notes-draft-v1-swe-opd`。
- 来源固定为 arXiv:2611.21020v1；实验数字按正文表格，明确摘要 Multilingual 基线 41.8 与表中 41.6 的差异，以及 ST 理论未裁剪与实际概率比裁剪的区别。
- `python3 scripts/swe-opd-lab.py` 用标准库重算附录 B.3 的 102-token 独立 logit 构造及本站三 token 例子，写入 `assets/swe-opd/results.json`。安装 matplotlib 后加 `--plot` 重绘 `support-escape.svg`；`pipeline.svg` 是手工教学重绘。两者均非模型训练复现或论文原图。
- 手机端图示在局部横向滚动，规则位于 `assets/swe-opd.css`；阅读器共用逻辑未变。已完成 1440 / 520 / 390px 排版、公式、图片、目录、搜索、下载和首页入口检查。本次仅完成本地整理，尚未提交或发布；同工作区原有未提交内容需要独立处理。
- 用户要求补齐论文原图后，新增 `assets/swe-opd/originals/`：原文 Figure 1–6 的 9 个原始资源及图 4 的本地组合容器；逐图来源、原文锚点与 SHA-256 见 `sources.json`。`python3 scripts/import-swe-opd-figures.py` 可重新导入并生成容器，原始面板以 data URI 原样嵌入。正文按章节放置原图及中文读图提示；图 4 的三个面板从左到右排布，未改绘曲线。更新供 `http://localhost:8000/` 本地阅读，未公开发布。
- 用户阅读反馈修订：§1.1 加入原图 1 的符号表与五步流程，§1.2 在公式前定义模型、下标及 batch 聚合符号；§1.3 集中比较已有 OPD 与本文贡献，并保留原文 vanilla OPD 的定位。§2.1 将式 3 分为“选候选、算质量、加权汇总”三行，§2.1–2.2 用同一四 token 例子讲解 RKL 与 ST。已逐式补齐其余符号、局部省略及图内记号说明；9 组公式编号和既有章节锚点保留。数值脚本和 `results.json` 新增四 token 算例。
