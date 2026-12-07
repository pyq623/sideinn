#!/usr/bin/env python3
"""Build 10 hand-journal summary cards (960x1280) for Score Centering.

Generates self-contained HTML pages using local MathJax (assets/vendor/tex-svg.js)
and renders them via headless Google Chrome into assets/score-centering/cards/card-01.jpg..card-10.jpg.
"""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "assets" / "score-centering" / "cards"
ART_DIR = OUT_DIR / "art"
BUILD_DIR = Path("/tmp/score-centering-cards-html")
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
MATHJAX_URI = (ROOT / "assets" / "vendor" / "tex-svg.js").as_uri()

THEMES = {
    "green": {"accent": "#245c46", "soft": "#edf3eb", "border": "#b8cdb8", "bar": "#245c46", "pill": "#dceadd"},
    "amber": {"accent": "#9a4b1e", "soft": "#f8efe2", "border": "#dcc09e", "bar": "#a55320", "pill": "#f2dec4"},
    "blue":  {"accent": "#265278", "soft": "#ebf1f6", "border": "#b3c7d8", "bar": "#265278", "pill": "#d8e6f1"},
    "plum":  {"accent": "#70355b", "soft": "#f4ebf2", "border": "#d2b6ca", "bar": "#70355b", "pill": "#ead6e5"},
}

PANEL3_SVG = """
<svg viewBox="0 0 360 228" xmlns="http://www.w3.org/2000/svg" style="width:100%;height:100%;display:block">
  <defs>
    <filter id="sticker" x="-15%" y="-15%" width="130%" height="130%">
      <feMorphology in="SourceAlpha" operator="dilate" radius="4.5" result="dilated"/>
      <feFlood flood-color="#ffffff" result="white"/>
      <feComposite in="white" in2="dilated" operator="in" result="outline"/>
      <feMerge><feMergeNode in="outline"/><feMergeNode in="SourceGraphic"/></feMerge>
    </filter>
    <radialGradient id="ring1" cx="45%" cy="40%" r="60%">
      <stop offset="0%" stop-color="#8bb1cf"/><stop offset="100%" stop-color="#628eb3"/>
    </radialGradient>
    <radialGradient id="ring2" cx="45%" cy="40%" r="60%">
      <stop offset="0%" stop-color="#f7f4ec"/><stop offset="100%" stop-color="#e7e0d2"/>
    </radialGradient>
    <radialGradient id="bull" cx="40%" cy="35%" r="65%">
      <stop offset="0%" stop-color="#e37c68"/><stop offset="100%" stop-color="#c35746"/>
    </radialGradient>
    <linearGradient id="mag" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#d46858"/><stop offset="100%" stop-color="#a84338"/>
    </linearGradient>
  </defs>
  <rect width="360" height="228" fill="#ebf1f6"/>
  <g filter="url(#sticker)">
    <!-- Target bullseye -->
    <circle cx="116" cy="116" r="66" fill="url(#ring1)" stroke="#303840" stroke-width="3.2"/>
    <circle cx="116" cy="116" r="44" fill="url(#ring2)" stroke="#303840" stroke-width="2.8"/>
    <circle cx="116" cy="116" r="23" fill="url(#bull)" stroke="#303840" stroke-width="2.8"/>
    <circle cx="116" cy="116" r="10" fill="#fff6e8" stroke="#303840" stroke-width="2.2"/>
    <!-- Subtle sparkles around center -->
    <path d="M62 46 L65 54 L73 57 L65 60 L62 68 L59 60 L51 57 L59 54 Z" fill="#e6b05c" stroke="#303840" stroke-width="1.6"/>
    <path d="M168 170 L170 175 L175 177 L170 179 L168 184 L166 179 L161 177 L166 175 Z" fill="#e6b05c" stroke="#303840" stroke-width="1.4"/>
    <!-- Curved pull trajectory from drifting dot back to bullseye -->
    <path d="M232 162 Q186 170 136 128" fill="none" stroke="#265278" stroke-width="3.4" stroke-dasharray="6 5" stroke-linecap="round"/>
    <polygon points="129,122 143,124 135,136" fill="#265278"/>
    <!-- Drifting dot -->
    <circle cx="240" cy="160" r="11" fill="#d96b57" stroke="#303840" stroke-width="2.6"/>
    <!-- Cute hand-drawn horseshoe magnet pulling toward center -->
    <g transform="translate(268,86) rotate(-24)">
      <path d="M-24,-26 L-24,6 C-24,26 24,26 24,6 L24,-26 L10,-26 L10,5 C10,14 -10,14 -10,5 L-10,-26 Z"
            fill="url(#mag)" stroke="#303840" stroke-width="3" stroke-linejoin="round"/>
      <rect x="-24" y="-36" width="14" height="12" rx="2" fill="#d6dfe6" stroke="#303840" stroke-width="2.6"/>
      <rect x="10" y="-36" width="14" height="12" rx="2" fill="#d6dfe6" stroke="#303840" stroke-width="2.6"/>
      <path d="M-22,-45 Q-17,-51 -12,-45" fill="none" stroke="#265278" stroke-width="2.2" stroke-linecap="round"/>
      <path d="M12,-45 Q17,-51 22,-45" fill="none" stroke="#265278" stroke-width="2.2" stroke-linecap="round"/>
    </g>
  </g>
  <!-- Center zero inside bullseye -->
  <text x="116" y="121" text-anchor="middle" font-size="13" font-weight="900" fill="#265278">0</text>
</svg>
"""

BASE_CSS = """
* { box-sizing: border-box; margin: 0; padding: 0; }
html, body {
  width: 960px; height: 1280px; overflow: hidden;
  font-family: "PingFang SC", -apple-system, BlinkMacSystemFont, "Helvetica Neue", sans-serif;
  color: #1f2b27;
  background: #f6f2e8;
}
.page {
  position: relative;
  width: 960px; height: 1280px;
  padding: 46px 58px 34px 72px;
  display: flex; flex-direction: column;
  background:
    radial-gradient(circle at 18% 12%, rgba(255,252,244,0.85), transparent 55%),
    radial-gradient(circle at 86% 88%, rgba(236,227,208,0.55), transparent 55%),
    #f6f2e8;
}
/* Subtle paper grain & left notebook crease */
.page::before {
  content: ""; position: absolute; inset: 0; pointer-events: none;
  background-image: radial-gradient(rgba(120,104,80,0.045) 1px, transparent 0);
  background-size: 18px 18px;
}
.page::after {
  content: ""; position: absolute; top: 0; bottom: 0; left: 36px; width: 2px;
  background: linear-gradient(180deg, rgba(160,145,120,0.16), rgba(160,145,120,0.28), rgba(160,145,120,0.16));
}
.top-bar {
  display: flex; justify-content: space-between; align-items: flex-start;
  margin-bottom: 14px; position: relative; z-index: 1;
}
.eyebrow {
  font-size: 24px; font-weight: 700; letter-spacing: 0.5px;
  color: var(--accent);
}
.page-num {
  font-family: "Bradley Hand", "Snell Roundhand", cursive;
  font-size: 36px; font-weight: 700; color: var(--accent);
  line-height: 1; padding: 0 6px 8px;
  border-bottom: 3px solid var(--accent);
  transform: rotate(-3deg);
}
h1.title {
  font-family: "Songti SC", "STSong", "Noto Serif CJK SC", serif;
  font-size: 60px; font-weight: 900; line-height: 1.15;
  color: #182522; letter-spacing: -0.5px;
  margin-bottom: 12px; position: relative; z-index: 1;
}
h1.cover-title {
  font-size: 72px; line-height: 1.14; margin-bottom: 18px;
}
.hl-bar {
  background: linear-gradient(180deg, transparent 58%, rgba(226,186,142,0.55) 58%, rgba(226,186,142,0.55) 95%, transparent 95%);
  padding: 0 6px;
}
.subtitle {
  font-size: 25.5px; font-weight: 700; color: var(--accent);
  line-height: 1.38; margin-bottom: 18px; position: relative; z-index: 1;
}
.content {
  flex: 1; display: flex; flex-direction: column; justify-content: flex-start; gap: 14px;
  position: relative; z-index: 1;
  padding-bottom: 12px;
}
.content > .box,
.content > .callout,
.content > .dashed-note {
  display: flex; flex-direction: column; justify-content: center;
}
.grow { flex: 1; }
.grow-2 { flex: 1.5; }
.box {
  background: rgba(255, 253, 248, 0.78);
  border: 2px solid var(--border);
  border-radius: 20px;
  padding: 20px 28px;
}
.box-title {
  position: relative;
  font-size: 24px; font-weight: 700; color: var(--accent);
  margin-bottom: 10px;
  padding-left: 15px;
  line-height: 1.35;
}
.box-title::before {
  content: "";
  position: absolute;
  left: 0; top: 6px;
  width: 6px; height: 20px; border-radius: 99px;
  background: var(--bar);
}
.desc p + p { margin-top: 8px; }
.math-block {
  text-align: center;
  font-size: 27px;
  padding: 6px 0;
  color: #182522;
}
.math-block.sm { font-size: 24px; }
.math-block.xs { font-size: 21.5px; }
code {
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.9em;
  background: rgba(30, 50, 44, 0.08);
  padding: 2px 7px;
  border-radius: 6px;
  color: #1b3f35;
}
.desc {
  font-size: 23px; line-height: 1.6; color: #2b3834;
}
.desc strong { color: #14201d; }
.callout {
  background: var(--soft);
  border-left: 7px solid var(--bar);
  border-radius: 8px 16px 16px 8px;
  padding: 18px 24px;
  font-size: 23px; line-height: 1.58; color: #1f2b27;
}
.callout strong { color: var(--accent); }
.dashed-note {
  border: 2px dashed var(--border);
  background: rgba(255,253,248,0.48);
  border-radius: 16px;
  padding: 16px 24px;
  font-size: 22px; line-height: 1.58; color: #2e3c38;
}
.dashed-note strong { color: #162320; }
.grid-2 {
  display: grid; grid-template-columns: 1fr 1fr; gap: 18px;
}
.panel-card {
  border-radius: 22px;
  padding: 15px 16px 14px;
  display: flex; flex-direction: column;
  border: 2.2px solid;
}
.panel-card.green { background: #edf3eb; border-color: #a7c3a8; }
.panel-card.amber { background: #f8efe2; border-color: #dab890; }
.panel-card.blue  { background: #ebf1f6; border-color: #a8bfd4; }
.panel-card.plum  { background: #f4ebf2; border-color: #caa8c0; }
.panel-head {
  display: flex; justify-content: space-between; align-items: baseline;
  margin-bottom: 8px;
}
.panel-tag {
  font-family: "Songti SC", Georgia, serif;
  font-size: 28px; font-weight: 900;
}
.panel-sub { font-size: 20px; font-weight: 700; opacity: 0.9; }
.panel-card.green .panel-tag, .panel-card.green .panel-sub { color: #205741; }
.panel-card.amber .panel-tag, .panel-card.amber .panel-sub { color: #9a491c; }
.panel-card.blue  .panel-tag, .panel-card.blue  .panel-sub { color: #234e74; }
.panel-card.plum  .panel-tag, .panel-card.plum  .panel-sub { color: #6e3459; }
.panel-art {
  position: relative;
  width: 100%; height: 244px; border-radius: 14px; overflow: hidden;
  display: flex; align-items: center; justify-content: center;
  margin-bottom: 10px;
}
.panel-art img {
  width: 100%; height: 100%; object-fit: cover; display: block;
}
/* Semantic tags anchored directly onto cover illustrations */
.art-tag {
  position: absolute;
  padding: 3px 9px;
  border-radius: 999px;
  font-size: 13.5px;
  font-weight: 800;
  line-height: 1.25;
  background: rgba(255, 255, 255, 0.94);
  border: 1.8px solid currentColor;
  box-shadow: 0 2px 6px rgba(24, 37, 34, 0.12);
  white-space: nowrap;
  z-index: 2;
}
.art-tag.green { color: #1f5942; }
.art-tag.blue  { color: #214d73; }
.art-tag.amber { color: #9a471a; }
.art-tag.red   { color: #a5382a; }
.art-tag.plum  { color: #6c3258; }
.art-tag.center-op {
  padding: 2px 9px;
  font-size: 16px;
  font-weight: 900;
  background: #fff4e2;
  color: #a8421b;
  border-width: 2px;
}
/* HTML flex diagrams (so all math uses real MathJax LaTeX) */
.flow-row {
  display: flex; align-items: center; justify-content: space-between; gap: 6px;
}
.flow-node {
  flex: 1; border-radius: 12px; border: 2px solid;
  padding: 10px 8px; text-align: center;
}
.flow-node.green { background: #e8f0e6; border-color: #245c46; color: #205741; }
.flow-node.amber { background: #f5e8d6; border-color: #a55320; color: #9a491c; }
.flow-node.blue  { background: #e5edf4; border-color: #265278; color: #234e74; }
.flow-node.plum  { background: #efe2ec; border-color: #70355b; color: #6e3459; }
.flow-node.red   { background: #fae9e5; border-color: #b24334; color: #a33628; }
.flow-node .fn-t { font-size: 18px; font-weight: 800; line-height: 1.25; }
.flow-node .fn-s { font-size: 14.5px; font-weight: 600; color: #364540; margin-top: 4px; line-height: 1.25; }
.flow-arrow { font-size: 24px; font-weight: 900; color: #5a6e65; flex-shrink: 0; line-height: 1; }
.prob-bar-row { display: flex; align-items: center; gap: 8px; }
.prob-seg {
  border-radius: 10px; border: 2px solid #245c46; padding: 10px 8px;
  text-align: center; font-size: 17px; font-weight: 800; color: #1e4d3a; white-space: nowrap;
}
.prob-pill {
  margin-top: 10px; text-align: center;
  background: #edf3eb; border: 1.6px solid #b8cdb8; border-radius: 999px;
  padding: 6px 16px; font-size: 17.5px; font-weight: 700; color: #245c46;
}
.hist-wrap { display: flex; align-items: stretch; gap: 10px; margin: 10px 0 8px; }
.hist-box {
  border-radius: 12px; padding: 10px 12px; display: flex; align-items: center; gap: 10px;
}
.hist-bars { display: flex; align-items: flex-end; gap: 5px; height: 54px; }
.hist-bars span { display: block; border-radius: 4px; }
.panel-foot {
  background: rgba(255,255,255,0.74);
  border-radius: 10px;
  padding: 9px 10px;
  text-align: center;
  font-size: 19.5px; font-weight: 700; color: #24322e;
}
.cover-banner {
  background: rgba(255, 252, 244, 0.84);
  border: 2px solid #dcc09e;
  border-radius: 18px;
  padding: 16px 24px;
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 8px;
}
.cover-slogan {
  font-family: "Songti SC", serif;
  font-size: 30px; font-weight: 800; color: #1f2b27;
  text-align: center; letter-spacing: 0.3px;
}
.cover-route {
  display: flex; align-items: center; gap: 10px; flex-wrap: wrap; justify-content: center;
  font-size: 18px; font-weight: 700; color: #6c5742;
}
.route-chip {
  background: #f4e6d2; color: #8c451c;
  padding: 3px 11px; border-radius: 999px; font-size: 17px;
}
.row-pill {
  display: grid; grid-template-columns: 165px 1fr 195px;
  align-items: center; gap: 16px;
  padding: 20px 22px; border-radius: 16px;
  border-left: 7px solid;
}
.row-pill.green { background: #e8f0e6; border-color: #245c46; }
.row-pill.amber { background: #f5e8d6; border-color: #a55320; }
.row-pill.blue  { background: #e5edf4; border-color: #265278; }
.row-pill.plum  { background: #efe2ec; border-color: #70355b; }
.row-key { font-size: 26px; font-weight: 800; }
.row-pill.green .row-key { color: #205741; }
.row-pill.amber .row-key { color: #9a491c; }
.row-pill.blue  .row-key { color: #234e74; }
.row-pill.plum  .row-key { color: #6e3459; }
.row-val { font-size: 22px; line-height: 1.45; color: #1f2b27; }
.row-badge {
  font-size: 19px; font-weight: 700; text-align: center;
  padding: 8px 10px; border-radius: 10px;
  background: rgba(255,255,255,0.76); color: #25332f;
}
table.neat {
  width: 100%; border-collapse: separate; border-spacing: 0;
  border: 2px solid var(--border); border-radius: 16px; overflow: hidden;
  background: rgba(255,253,248,0.85);
  font-size: 22px;
}
table.neat th {
  background: var(--soft); color: var(--accent);
  font-weight: 800; padding: 14px 14px; text-align: left;
  border-bottom: 2px solid var(--border);
}
table.neat td {
  padding: 14px 14px; border-bottom: 1.5px solid rgba(180,190,185,0.45);
  vertical-align: middle; line-height: 1.4;
}
table.neat tr:last-child td { border-bottom: none; }
.qa-item {
  padding: 17px 0;
  border-bottom: 1.8px dashed var(--border);
}
.qa-item:first-child { padding-top: 6px; }
.qa-item:last-of-type { border-bottom: none; padding-bottom: 6px; }
.qa-q {
  font-size: 24px; font-weight: 800; color: var(--accent);
  margin-bottom: 6px;
}
.qa-a { font-size: 22px; line-height: 1.56; color: #24322e; }
.boundary-grid {
  display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px;
}
.boundary-card {
  background: var(--soft);
  border: 1.8px solid var(--border);
  border-top: 5px solid var(--bar);
  border-radius: 14px;
  padding: 14px 16px;
}
.boundary-card h4 {
  font-size: 20px; font-weight: 800; color: var(--accent);
  margin-bottom: 6px;
}
.boundary-card p {
  font-size: 18.5px; line-height: 1.48; color: #273631;
}
.footer {
  margin-top: auto; padding-top: 12px;
  border-top: 1.8px solid rgba(150,145,130,0.35);
  display: flex; justify-content: space-between; align-items: center;
  font-size: 20px; color: #67726d; position: relative; z-index: 1;
}
mjx-container { display: inline-block !important; vertical-align: middle; }
mjx-container[display="true"] { display: block !important; margin: 4px 0 !important; }
"""


def wrap_html(theme_key, eyebrow, page_str, title_html, subtitle, body_html, footer_left, is_cover=False):
    t = THEMES[theme_key]
    title_cls = "title cover-title" if is_cover else "title"
    sub_html = f'<div class="subtitle">{subtitle}</div>' if subtitle else ""
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<style>
:root {{
  --accent: {t['accent']};
  --soft: {t['soft']};
  --border: {t['border']};
  --bar: {t['bar']};
  --pill: {t['pill']};
}}
{BASE_CSS}
</style>
<script>
window.MathJax = {{
  tex: {{ inlineMath: [['$','$']], displayMath: [['$$','$$']] }},
  svg: {{ fontCache: 'none' }},
  startup: {{
    pageReady: () => MathJax.startup.defaultPageReady().then(() => {{
      document.documentElement.setAttribute('data-math-ready', '1');
    }})
  }}
}};
</script>
<script src="{MATHJAX_URI}"></script>
</head>
<body>
<div class="page">
  <div class="top-bar">
    <div class="eyebrow">{eyebrow}</div>
    <div class="page-num">{page_str}</div>
  </div>
  <h1 class="{title_cls}">{title_html}</h1>
  {sub_html}
  <div class="content">
    {body_html}
  </div>
  <div class="footer">
    <span>{footer_left}</span>
    <span>大模型后训练 · 公式速览</span>
  </div>
</div>
</body>
</html>
"""


def build_cards():
    p1 = (ART_DIR / "panel-1.jpg").as_uri()
    p2 = (ART_DIR / "panel-2.jpg").as_uri()
    p4 = (ART_DIR / "panel-4.jpg").as_uri()

    cards = []

    # 01 / 10 — Cover (Visual-first, 4 semantically annotated hand-drawn panels, balanced full-page layout)
    cards.append(wrap_html(
        "amber", "大模型后训练 · 专题图解", "01 / 10",
        'Score Centering<br><span class="hl-bar">怎么把漂移减掉？</span>',
        "",
        f"""
        <div class="grid-2" style="gap:18px;">
          <div class="panel-card green">
            <div class="panel-head"><span class="panel-tag">Mismatch</span><span class="panel-sub">两个引擎</span></div>
            <div class="panel-art">
              <img src="{p1}" alt="">
              <span class="art-tag blue" style="top:10px; left:10px;">Sampler（推理）</span>
              <span class="art-tag green" style="top:10px; right:10px;">Trainer（训练）</span>
              <span class="art-tag center-op" style="top:46%; left:50%; transform:translate(-50%,-50%);">$q \\neq p_\\theta$</span>
              <span class="art-tag blue" style="bottom:10px; left:10px;">采样生成 $a\\sim q$</span>
              <span class="art-tag green" style="bottom:10px; right:10px;">求导 $\\nabla\\log p_\\theta$</span>
            </div>
            <div class="panel-foot">Sampler $q$ $\\neq$ Trainer $p_\\theta$</div>
          </div>
          <div class="panel-card amber">
            <div class="panel-head"><span class="panel-tag">Drift</span><span class="panel-sub">公共奖励漂移</span></div>
            <div class="panel-art">
              <img src="{p2}" alt="">
              <span class="art-tag amber" style="top:10px; left:10px;">公共奖励 $\\mu_A$ ($+c$)</span>
              <span class="art-tag red" style="top:10px; right:10px;">期望 $m_q \\neq 0$</span>
              <span class="art-tag amber" style="bottom:10px; left:10px;">天平失衡</span>
              <span class="art-tag red" style="bottom:10px; right:10px;">漂移风 $\\mu_A m_q \\to$</span>
            </div>
            <div class="panel-foot">均值 $m_q\\neq 0 \\Rightarrow$ 多出 $\\mu_A m_q$</div>
          </div>
          <div class="panel-card blue">
            <div class="panel-head"><span class="panel-tag">Centering</span><span class="panel-sub">拉回零均值</span></div>
            <div class="panel-art">
              {PANEL3_SVG}
              <span class="art-tag blue" style="top:10px; left:10px;">靶心：$\\mathbb E_q[\\widetilde s_\\theta]=0$</span>
              <span class="art-tag red" style="top:10px; right:10px;">磁铁：减去 $m_q$</span>
              <span class="art-tag red" style="bottom:10px; right:10px;">偏离梯度 $s_\\theta(a)$</span>
            </div>
            <div class="panel-foot">减去 $m_q$，logits 变为 $e_a - q$</div>
          </div>
          <div class="panel-card plum">
            <div class="panel-head"><span class="panel-tag">TIS &amp; Top-$k$</span><span class="panel-sub">组合与近似</span></div>
            <div class="panel-art">
              <img src="{p4}" alt="">
              <span class="art-tag plum" style="top:10px; left:10px;">TIS 裁剪 $w \\le c_{{\\max}}$</span>
              <span class="art-tag plum" style="top:10px; right:10px;">Top-$k$ 头部 $\\mathcal H$</span>
              <span class="art-tag plum" style="bottom:10px; left:10px;">剪掉极端权重</span>
              <span class="art-tag amber" style="bottom:10px; right:10px;">尾部缩放 $\\rho=Q/P$</span>
            </div>
            <div class="panel-foot">先加权再中心化 · 保留尾部质量</div>
          </div>
        </div>
        <div class="cover-banner grow">
          <div class="cover-slogan">三步读懂漂移、反向传播与 <span style="border-bottom:4px solid #c5884a; padding-bottom:2px;">三词手算</span>。</div>
          <div class="cover-route">
            <span class="route-chip">02–04 漂移成因</span>
            <span>→</span>
            <span class="route-chip">05–07 中心化与手算</span>
            <span>→</span>
            <span class="route-chip">08–10 TIS · Top-k · 速查</span>
          </div>
        </div>
        """,
        "支线客栈 · 技术笔记",
        is_cover=True,
    ))

    # 02 / 10 — Global symbol & jargon legend + 1-step pipeline visual
    cards.append(wrap_html(
        "green", "先看全局 · 符号与名词", "02 / 10",
        "一张卡认全所有符号",
        "固定第 $t$ 步前上下文 $h_t$，对词表 $\\mathcal V$ 预测下一词（候选词 $v\\in\\mathcal V$）。",
        """
        <div style="display:flex; justify-content:space-between; padding:0 22px; font-size:21px; font-weight:700; color:#5a6b63; margin-bottom:-4px;">
          <span>符号 / 角色</span><span style="margin-left:36px;">含义</span><span>求导时怎么处理</span>
        </div>
        <div class="row-pill green grow">
          <div class="row-key">Sampler $q$</div>
          <div class="row-val">推理引擎实际采样分布<br><span style="color:#4b5e56;font-size:19px;">行为分布 (behavior policy)</span></div>
          <div class="row-badge">历史数据 · 冻结</div>
        </div>
        <div class="row-pill blue grow">
          <div class="row-key">Trainer $p_\\theta$</div>
          <div class="row-val">训练引擎重算的概率分布<br><span style="color:#4b5e56;font-size:19px;">当前参数 $\\theta$ 对应的目标策略</span></div>
          <div class="row-badge">对参数 $\\theta$ 求导</div>
        </div>
        <div class="row-pill amber grow">
          <div class="row-key">Score $s_\\theta$</div>
          <div class="row-val">对数概率梯度 $s_\\theta(v)=\\nabla_\\theta\\log p_\\theta(v)$<br><span style="color:#4b5e56;font-size:19px;">实采 token 记为 $a\\sim q$，优势/奖励记为 $A$</span></div>
          <div class="row-badge">$A$ 冻结 · $s_\\theta$ 求导</div>
        </div>
        <div class="row-pill plum grow">
          <div class="row-key">$\\operatorname{sg}(\\cdot)$</div>
          <div class="row-val">stop-gradient（等价 <code>.detach()</code>）<br><span style="color:#4b5e56;font-size:19px;">前向保留数值，反向导数为 $0$</span></div>
          <div class="row-badge">阻断梯度回传</div>
        </div>
        <div class="box grow" style="padding:18px 22px;">
          <div class="box-title" style="margin-bottom:10px;">单步链路：4 个角色怎么接力</div>
          <div class="flow-row">
            <div class="flow-node green">
              <div class="fn-t">Sampler $q$</div>
              <div class="fn-s">采 $a\\sim q$（冻结）</div>
            </div>
            <span class="flow-arrow">→</span>
            <div class="flow-node amber">
              <div class="fn-t">打分 / 优势 $A$</div>
              <div class="fn-s">评判该步好坏（冻结）</div>
            </div>
            <span class="flow-arrow">→</span>
            <div class="flow-node blue">
              <div class="fn-t">Trainer $p_\\theta$</div>
              <div class="fn-s">重算 $p_\\theta$ 与 $s_\\theta$（求导）</div>
            </div>
            <span class="flow-arrow">→</span>
            <div class="flow-node plum">
              <div class="fn-t">更新参数 $\\theta$</div>
              <div class="fn-s">用 $A\\,s_\\theta$ 驱动更新</div>
            </div>
          </div>
        </div>
        <div class="dashed-note grow" style="padding:18px 24px;">
          <div><strong>核心名词与下页衔接</strong>　<strong>on-policy</strong>（$q=p_\\theta$）时 score 天然零均值（见 <strong>03/10</strong>）；<strong>off-policy</strong>（$q\\neq p_\\theta$，即 <strong>mismatch</strong>）时零均值被破坏，产生 <strong>drift（漂移，见 04/10）</strong>。</div>
        </div>
        """,
        "支线客栈 · Score Centering",
    ))

    # 03 / 10 — Why on-policy score has zero mean (complete chained derivation + clear bar diagram + R defined)
    cards.append(wrap_html(
        "green", "起点 · On-policy 零均值", "03 / 10",
        "为什么 On-policy 零均值？",
        "接 02/10：On-policy 指采样与训练同分布（$q=p_\\theta$），此时 score 期望恒为 0。",
        """
        <div class="box grow" style="padding:14px 24px;">
          <div class="box-title" style="margin-bottom:4px; font-size:21.5px;">式 1 · 对词表候选词 $v\\in\\mathcal V$ 求期望（$q=p_\\theta$）</div>
          <div class="math-block xs" style="padding:2px 0;">$$\\begin{aligned}
          s_\\theta(v)&=\\nabla_\\theta\\log p_\\theta(v),\\\\
          \\mathbb E_{v\\sim p_\\theta}[s_\\theta(v)]&=\\sum_{v\\in\\mathcal V} p_\\theta(v)\\,\\nabla_\\theta\\log p_\\theta(v)=\\sum_{v\\in\\mathcal V} \\nabla_\\theta p_\\theta(v)\\\\
          &=\\nabla_\\theta\\!\\Bigl(\\sum_{v\\in\\mathcal V} p_\\theta(v)\\Bigr)=\\nabla_\\theta 1=0
          \\end{aligned}$$</div>
          <div class="desc" style="margin-top:5px; font-size:19.5px; line-height:1.48;">
            <strong>由式 1 可见</strong>：链式法则消掉 $p_\\theta(v)$，且全词表概率和恒为常数 $1$。单个词 $s_\\theta(v)\\neq 0$，但按<strong>同分布 $p_\\theta$</strong> 加权必抵消。
          </div>
        </div>
        <div class="box" style="padding:12px 24px;">
          <div class="box-title" style="margin-bottom:6px; font-size:20.5px;">直觉图解：假设词表仅 3 词 $v_1,v_2,v_3$，调参让 $v_1$ 概率涨 $+0.04$</div>
          <div class="prob-bar-row">
            <div class="prob-seg" style="flex:4.2; background:#cde0cf; padding:6px 8px; line-height:1.3;">
              <div style="font-size:15.5px;">词 $v_1$：原概率 $0.50$</div>
              <div style="font-size:14.5px; color:#1c6444;">调参变化 $+0.04\\uparrow$</div>
            </div>
            <div class="prob-seg" style="flex:3.6; background:#dfebd8; padding:6px 8px; line-height:1.3;">
              <div style="font-size:15.5px;">词 $v_2$：原概率 $0.30$</div>
              <div style="font-size:14.5px; color:#9c382c;">被迫降 $-0.02\\downarrow$</div>
            </div>
            <div class="prob-seg" style="flex:3.2; background:#edf4e8; padding:6px 8px; line-height:1.3;">
              <div style="font-size:15.5px;">词 $v_3$：原概率 $0.20$</div>
              <div style="font-size:14.5px; color:#9c382c;">被迫降 $-0.02\\downarrow$</div>
            </div>
            <div style="font-size:17px; font-weight:900; color:#245c46; white-space:nowrap;">总和 $=1$</div>
          </div>
          <div class="prob-pill" style="margin-top:7px; padding:4px 12px; font-size:15.5px;">总概率不能超 1 $\\Rightarrow$ 涨跌必抵消：$(+0.04)+(-0.02)+(-0.02)=0$，即 $\\sum_v \\nabla_\\theta p_\\theta(v)\\equiv 0$</div>
        </div>
        <div class="box grow" style="padding:14px 24px;">
          <div class="box-title" style="margin-bottom:4px; font-size:21.5px;">式 2 · 由此推出：策略梯度与 baseline（基线）不变性</div>
          <div class="math-block xs" style="padding:2px 0;">$$\\begin{aligned}
          \\nabla_\\theta\\mathbb E_{p_\\theta}[R]&=\\mathbb E_{p_\\theta}[R\\,s_\\theta],\\\\
          \\mathbb E_{p_\\theta}[(R-b)s_\\theta]&=\\mathbb E_{p_\\theta}[R\\,s_\\theta]-b\\,\\mathbb E_{p_\\theta}[s_\\theta]=\\mathbb E_{p_\\theta}[R\\,s_\\theta]
          \\end{aligned}$$</div>
          <div class="desc" style="margin-top:5px; font-size:19.5px; line-height:1.48;">
            其中 $R$ 为动作拿到的<strong>奖励</strong>（或优势 $A$），$b$ 为与动作无关的常数<strong>基线（baseline）</strong>，故可提到期望外；<strong>正因式 1 保证了 $\\mathbb E_{p_\\theta}[s_\\theta]=0$</strong>，减去的 $-b\\,\\mathbb E_{p_\\theta}[s_\\theta]$ 自动为 $0$——即<strong>给所有动作同加或同减一个常数，不改变期望更新方向</strong>。
          </div>
        </div>
        <div class="callout grow" style="padding:13px 22px; font-size:19px; line-height:1.5;">
          <div><strong>用两词例子验证式 2</strong>　假设词表只有词 A、B，概率 $p=(0.7,0.3)$，对 A 的输出分数（logit）求导得 $s=(0.3,-0.7)$（按 $p$ 加权均值 $=0$）。<strong>当</strong>奖励 $R=(1,-1)$ 时，由式 2 算得期望梯度 $=0.7(1)(0.3)+0.3(-1)(-0.7)=\\mathbf{0.42}$；<strong>如果</strong>把两词奖励全体 $+5$（对应 $b=-5$）变成 $(6,4)$，梯度仍是 $1.26-0.84=\\mathbf{0.42}$，<strong>正好验证了基线不变性</strong>。<strong>然而</strong>这一切全靠 $q=p_\\theta$；<strong>一旦</strong>变成 off-policy（$q\\neq p_\\theta$），零均值失效，多出的 $+5$ 会变成漂移（见 <strong>04/10</strong>）。</div>
        </div>
        """,
        "Policy Gradient · REINFORCE",
    ))

    # 04 / 10 — How mismatch turns into drift
    cards.append(wrap_html(
        "amber", "病因 · Mismatch 变成 Drift", "04 / 10",
        "换了分布 $q$，漂移怎么来？",
        "接 03/10：当 $q\\neq p_\\theta$（off-policy）时，动作由 $q$ 抽样、score 按 $p_\\theta$ 算，零均值失效。",
        """
        <div class="box grow-2" style="padding:18px 26px;">
          <div class="box-title" style="margin-bottom:6px;">式 3–4 · 非零均值 $m_q$ 与「信号 + 漂移」分解</div>
          <div class="math-block sm" style="padding:3px 0;">$$m_q=\\mathbb E_{v\\sim q}[s_\\theta(v)]=\\sum_{v\\in\\mathcal V} q(v)\\nabla_\\theta\\log p_\\theta(v)\\neq 0$$</div>
          <div class="math-block sm" style="padding:3px 0;">$$g_{\\rm naive}=\\mathbb E_q[A\\,s_\\theta]=\\underbrace{\\operatorname{Cov}_q(A,s_\\theta)}_{\\text{纯相对信号（协方差）}}+\\underbrace{\\mu_A\\, m_q}_{\\text{漂移 drift}}$$</div>
          <div class="desc" style="margin-top:8px; font-size:20px; line-height:1.54;">
            <p><strong>因为</strong>动作由 $q$ 抽样、score 按 $p_\\theta$ 计算，式 3 中的 $q(v)$ 无法与分母 $p_\\theta(v)$ 抵消，<strong>所以</strong> score 在 $q$ 下的均值 $m_q\\neq 0$。<strong>于是</strong>将普通未中心化梯度 $g_{\\rm naive}=\\mathbb E_q[A\\,s_\\theta]$ 拆成式 4 时（$\\mu_A=\\mathbb E_q[A]$ 为当前前缀平均优势），除了纯相对信号 $\\operatorname{Cov}_q(A,s_\\theta)$ 外，必然多出一项漂移 $\\mu_A m_q$。</p>
            <p><strong>因此</strong>，只要所有优势同加常数 $c$，梯度就会凭空多出 $c\\,m_q$，基线不变性失效；且 $m_q=-\\nabla_\\theta D_{\\rm KL}(q\\|p_\\theta)$（KL 散度负梯度），会随 $\\mu_A$ 正负把策略反复拉偏。</p>
          </div>
        </div>
        <div class="box" style="padding:14px 20px;">
          <div class="flow-row" style="gap:8px;">
            <div class="flow-node amber" style="flex:0.82;">
              <div class="fn-t">普通梯度 $g_{\\rm naive}$</div>
              <div class="fn-s">$\\mathbb E_q[A\\,s_\\theta]$</div>
            </div>
            <span class="flow-arrow" style="color:#9a4b1e;">$=$</span>
            <div class="flow-node green" style="flex:1.15;">
              <div class="fn-t">✓ 纯相对信号 $\\operatorname{Cov}_q(A,s_\\theta)$</div>
              <div class="fn-s">只看“谁比谁好”，对 $+c$ 不变</div>
            </div>
            <span class="flow-arrow" style="color:#a5382a;">$+$</span>
            <div class="flow-node red" style="flex:1.05;">
              <div class="fn-t">✗ 漂移项 $\\mu_A m_q$</div>
              <div class="fn-s">奖励同加 $+c$，凭空多出 $c\\,m_q$</div>
            </div>
          </div>
        </div>
        <div class="callout grow" style="padding:16px 24px; font-size:21px; line-height:1.55;">
          <div><strong>两词手算例子</strong>　沿用 03/10 的两词例子：trainer 概率 $p=(0.7,0.3)$，对 A 的 logit 求导得 $s=(0.3,-0.7)$，按 $p$ 加权均值为 $0$；<strong>但</strong>换成 sampler $q=(0.8,0.2)$ 后，均值立刻变成 $m_q=0.8(0.3)+0.2(-0.7)=\\mathbf{+0.1\\neq 0}$。此时若把奖励全体 $+5$，梯度就会凭空多出 $5\\times 0.1=\\mathbf{+0.5}$ 的漂移。</div>
        </div>
        <div class="dashed-note grow" style="padding:15px 24px; font-size:20.5px; line-height:1.55;">
          <div><strong>为什么 GRPO 减过组均值还不够？</strong>　虽然 GRPO 已在「同一题多条回答」间减过组均值（设第 $i$ 条回答优势为 $A_i$、中间前缀为 $h_i$，满足 $\\sum_i A_i=0$），但各条回答走到中间时前缀 $h_i$ 不同、对应的漂移 $m_q(h_i)$ 也不同，因此推不出总漂移 $\\sum_i A_i m_q(h_i)=0$，仍需逐前缀中心化（见 <strong>05/10</strong>）。</div>
        </div>
        """,
        "Score Centering · arXiv:2609.20807",
    ))

    # 05 / 10 — What SC subtracts & how backpropagation actually works
    cards.append(wrap_html(
        "blue", "解药 · 中心化与反向传播", "05 / 10",
        "$p_\\theta$ 消掉了，反向传播走哪？",
        "接 04/10：先定义无漂移的目标梯度 $\\widetilde s_\\theta$，再看它在 logits 层如何抵消 $p_\\theta$ 并回传 trainer。",
        """
        <div class="box grow-2" style="padding:16px 26px;">
          <div class="box-title" style="margin-bottom:4px; font-size:22px;">式 5–6 · 完整展开去漂移与 logits 空间基准对齐</div>
          <div class="math-block xs" style="padding:2px 0;">$$\\begin{aligned}
          \\widetilde s_\\theta(a)&=s_\\theta(a)-m_q\\quad\\bigl(\\mathbb E_q[\\widetilde s_\\theta]=0\\bigr),\\\\
          g_{\\rm SC}&=\\mathbb E_q[A\\,\\widetilde s_\\theta]=\\mathbb E_q[A\\,s_\\theta]-\\mu_A m_q=\\operatorname{Cov}_q(A,s_\\theta)
          \\end{aligned}$$</div>
          <div class="math-block xs" style="padding:2px 0;">$$\\widetilde s_z(a)=(e_a-p_\\theta)-(q-p_\\theta)=e_a-q,\\qquad \\widetilde s_\\theta(a)=J_\\theta^\\top(e_a-q)$$</div>
          <div class="desc" style="margin-top:6px; font-size:18.8px; line-height:1.48;">
            <p>其中 $\\widetilde s_\\theta$ 是中心化后的 score，$g_{\\rm SC}$ 为 <strong>Score Centering（简称 SC）</strong> 的期望梯度：式 5 直接减掉式 4 的漂移项 $\\mu_A m_q$，只留纯相对信号 $\\operatorname{Cov}_q(A,s_\\theta)$。</p>
            <p><strong>式 6 的核心意义是把更新基准中心从 $p_\\theta$ 对齐到 $q$</strong>（$z_\\theta$ 为 logits，$e_a$ 为实采词 $a$ 的 one-hot，$J_\\theta=\\partial z_\\theta/\\partial\\theta$ 为 trainer 雅可比矩阵）：普通梯度 $e_a-p_\\theta$ 按 $p_\\theta$ 压低其余词，但词实际按 $q$ 抽样，中心错位致漂移；SC 改为 $\\widetilde s_z(a)=e_a-q$，按真实采样分布 $q$ 压低其余词，期望恰好为 $q-q=0$，再经 trainer 自己的 $J_\\theta^\\top$ 回传参数。</p>
          </div>
        </div>
        <div class="box grow" style="padding:14px 24px;">
          <div class="box-title" style="margin-bottom:6px; font-size:21px;">前向计算 vs 反向传播路径对照</div>
          <div style="font-size:15.5px; font-weight:800; color:#586a76; margin-bottom:5px;">前向 Forward（Trainer 重算）：</div>
          <div class="flow-row" style="gap:10px; margin-bottom:10px;">
            <div class="flow-node amber" style="flex:0.85; padding:8px 8px;"><div class="fn-t">参数 $\\theta$</div></div>
            <span class="flow-arrow" style="color:#7a8b96;">→</span>
            <div class="flow-node green" style="flex:1.15; padding:8px 8px;"><div class="fn-t">Trainer 网络 $\\to z_\\theta$</div></div>
            <span class="flow-arrow" style="color:#7a8b96;">→</span>
            <div class="flow-node blue" style="flex:1.1; padding:8px 8px;"><div class="fn-t">$\\mathrm{softmax} \\to \\log p_\\theta$</div></div>
          </div>
          <div style="font-size:15.5px; font-weight:800; color:#265278; margin-bottom:5px;">反向 Backward（$p_\\theta$ 在 logits 层抵消，梯度沿 Trainer 回传）：</div>
          <div class="flow-row" style="gap:10px; margin-bottom:9px;">
            <div class="flow-node amber" style="flex:0.85; padding:8px 8px;">
              <div class="fn-t">更新参数 $\\theta$</div>
              <div class="fn-s">按 $A\\,\\widetilde s_\\theta$ 更新</div>
            </div>
            <span class="flow-arrow" style="color:#245c46;">←</span>
            <div class="flow-node green" style="flex:1.15; padding:8px 8px;">
              <div class="fn-t">Trainer 计算图</div>
              <div class="fn-s">乘 Jacobian $J_\\theta^\\top$</div>
            </div>
            <span class="flow-arrow" style="color:#265278;">←</span>
            <div class="flow-node blue" style="flex:1.1; padding:8px 8px;">
              <div class="fn-t">Logits 梯度 $\\widetilde s_z$</div>
              <div class="fn-s">$e_a - q$（$q$ 冻结）</div>
            </div>
          </div>
          <div style="text-align:center; background:#f9ece9; border:1.4px solid #d5a39c; border-radius:999px; padding:4px 14px; font-size:15.5px; font-weight:700; color:#9c382c;">
            ✕ 绝不回传给 Sampler：$q$ 只提供冻结常数中心，全部梯度走 Trainer
          </div>
        </div>
        <div class="callout" style="padding:13px 22px; font-size:19.5px; line-height:1.48;">
          <div><strong>承上启下</strong>　本页式 5–6 定义了我们想要的<strong>无漂移目标梯度 $A\\,\\widetilde s_\\theta(a)$</strong>；实际代码不必显式构造 $J_\\theta$，下页 <strong>06/10</strong> 构造一个标量 loss，让 PyTorch 自动求导直接产出它。</div>
        </div>
        """,
        "Score Centering · Backprop & Chain Rule",
    ))

    # 06 / 10 — Scalar surrogate loss & implementation pitfalls
    cards.append(wrap_html(
        "blue", "落地 · 单次 Backward 写法", "06 / 10",
        "一个标量 Loss 搞定反传",
        "接 05/10：构造标量代理损失，让一次 backward 自动产出目标梯度 $A\\,\\widetilde s_\\theta(a)$。",
        """
        <div class="box grow" style="padding:18px 26px;">
          <div class="box-title">式 7 · 全词表 SC 代理损失 $\\ell_{\\rm SC}$（surrogate loss）</div>
          <div class="math-block sm">$$\\ell_{\\rm SC}=-\\operatorname{sg}(A)\\left[\\log p_\\theta(a)-\\sum_{v\\in\\mathcal V} \\operatorname{sg}(q(v))\\log p_\\theta(v)\\right]$$</div>
          <div class="desc" style="margin-top:8px; font-size:21px; line-height:1.56;">
            <strong>因为</strong> $A$ 与 $q(v)$ 都被 $\\operatorname{sg}(\\cdot)$ 冻结，对 $\\theta$ 求导时只对两处 $\\log p_\\theta$ 求导，分别产出 $s_\\theta(a)$ 与 $\\sum_v q(v)s_\\theta(v)=m_q$；配上最前面的负号适配梯度下降，<strong>因此</strong> $-\\nabla_\\theta\\ell_{\\rm SC}=A\\bigl(s_\\theta(a)-m_q\\bigr)=\\mathbf{A\\,\\widetilde s_\\theta(a)}$，一次 <code>backward()</code> 就自动算出了式 5 的目标梯度。
          </div>
        </div>
        <div class="box grow" style="padding:18px 26px;">
          <div class="box-title">式 8 · 纯 SC 的 logit 等价形式</div>
          <div class="math-block sm">$$\\log p_\\theta(a)-\\sum_v q(v)\\log p_\\theta(v)=z_\\theta(a)-\\sum_v q(v)z_\\theta(v)$$</div>
          <div class="desc" style="margin-top:8px; font-size:21px; line-height:1.56;">
            把 $\\log p_\\theta(v)=z_\\theta(v)-\\log Z_\\theta$ 代入（$Z_\\theta=\\sum_u e^{z_\\theta(u)}$ 为 softmax 归一化常数），第一项带出 $-\\log Z_\\theta$，第二项<strong>因为</strong> $\\sum_v q(v)=1$ 也恰好提出 $-\\log Z_\\theta$，两项相减后 $\\log Z_\\theta$ 自动抵消；直接对右侧关于 logits $z_\\theta$ 求导，得到的正是式 6 的 $\\widetilde s_z(a)=e_a-q$。
          </div>
        </div>
        <div class="callout grow" style="background:#f9ece9; border-left-color:#b24334; padding:16px 24px; font-size:21px; line-height:1.54;">
          <div><strong style="color:#a33628;">最常见实现坑（千万别 detach 错！）</strong><br>
          中心项 $\\sum_v \\operatorname{sg}(q(v))\\log p_\\theta(v)$ 里<strong>必须保留 $\\log p_\\theta(v)$ 的梯度</strong>！若把整个中心标量 <code>.detach()</code>，其导数为 0，SC 修正直接失效。</div>
        </div>
        <div class="dashed-note grow" style="padding:15px 24px; font-size:20.5px; line-height:1.54;">
          <div><strong>区分梯度和数值</strong>　即使 $p_\\theta=q$，第二项的<strong>梯度为 0</strong>，但 loss 数值等于分布的熵 $H(q)>0$（日志不为 0 属正常）；下页 <strong>07/10</strong> 用具体数字验证。</div>
        </div>
        """,
        "Score Centering · PyTorch Autograd",
    ))

    # 07 / 10 — 3-token hand calculation
    cards.append(wrap_html(
        "green", "手算验证 · 三个 Token", "07 / 10",
        "用数字看见漂移消失",
        "接 06/10：固定前缀取 3 个词，手算对比普通更新、SC 与完整重要性采样（IS, Importance Sampling）。",
        """
        <div class="box grow" style="padding:18px 26px;">
          <div class="box-title" style="margin-bottom:6px;">式 9–10 · 教学输入与 logits 空间算例</div>
          <div class="math-block sm" style="padding:3px 0;">$$p=(0.5,0.3,0.2),\\quad q=(0.7,0.2,0.1),\\quad A=(1,0,-1)$$</div>
          <div class="desc" style="margin-top:6px; font-size:20px; line-height:1.54;">
            <p>在 logits 空间单步 score 为 $e_a-p$，按 $q$ 求期望时第一项 $\\sum_a q(a)A(a)e_a$ 即逐元素乘 $q\\odot A=(0.7,0,-0.1)$，第二项把常数向量 $p$ 提到外边就是 $-\\mu_A p$（这里 $\\mu_A=0.7(1)+0.1(-1)=0.6$），<strong>所以</strong> $g_{\\rm naive}=q\\odot A-\\mu_A p=(0.40,-0.18,-0.22)$。</p>
            <p>同理，SC 把中心从 $p$ 换成 $q$，得 $g_{\\rm SC}=q\\odot A-\\mu_A q=(0.28,-0.12,-0.16)$，漂移方向 $m_q=q-p=(0.2,-0.1,-0.1)$。</p>
          </div>
        </div>
        <table class="neat" style="font-size:21.5px;">
          <thead>
            <tr>
              <th style="width:150px; padding:16px 14px;">方法</th>
              <th style="padding:16px 14px;">原始 $A=(1,0,-1)$</th>
              <th style="padding:16px 14px;">全体 $+5$：$A=(6,5,4)$</th>
              <th style="width:150px; padding:16px 14px;">常数 $A\\equiv c$</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td style="padding:16px 14px;"><strong>普通更新</strong></td>
              <td style="padding:16px 14px;">$(0.40,-0.18,-0.22)$</td>
              <td style="padding:16px 14px; color:#a33628;font-weight:700;">$(1.40,-0.68,-0.72)$</td>
              <td style="padding:16px 14px; color:#a33628;">$c\\,m_q\\neq 0$</td>
            </tr>
            <tr style="background:#edf5ee;">
              <td style="padding:16px 14px;"><strong style="color:#205741;">精确 SC</strong></td>
              <td style="padding:16px 14px;"><strong>$(0.28,-0.12,-0.16)$</strong></td>
              <td style="padding:16px 14px; color:#205741;font-weight:800;">不变 ✓</td>
              <td style="padding:16px 14px; color:#205741;font-weight:800;">期望 = 0 ✓</td>
            </tr>
            <tr>
              <td style="padding:16px 14px;"><strong>完整 IS</strong></td>
              <td style="padding:16px 14px;">$(0.35,-0.09,-0.26)$</td>
              <td style="padding:16px 14px; color:#205741;font-weight:800;">不变 ✓</td>
              <td style="padding:16px 14px; color:#205741;font-weight:800;">期望 = 0 ✓</td>
            </tr>
          </tbody>
        </table>
        <div class="callout grow" style="padding:16px 24px; font-size:21px; line-height:1.55;">
          <div><strong>两个关键发现</strong>　① 普通更新在全体 $+5$ 后多出 $5m_q=(1.0,-0.5,-0.5)$ 巨大漂移；② <strong>$g_{\\rm SC}\\neq g_{\\rm IS}$</strong>（$g_{\\rm IS}$ 为乘权重 $w=p/q$ 后的完整 IS 梯度），因 SC 是 $q$ 下协方差，IS 是 $p$ 下协方差。</div>
        </div>
        <div class="dashed-note grow" style="padding:15px 24px; font-size:20.5px; line-height:1.55;">
          <div><strong>实用诊断法</strong>　把所有奖励设为同一常数 $A\\equiv c$，若多次平均梯度仍偏离 0 则残留 drift；IS 权重过大裁剪后怎么与 SC 组合见 <strong>08/10</strong>。</div>
        </div>
        """,
        "check-score-centering.py · 精确核验",
    ))

    # 08 / 10 — Combining SC with IS / TIS
    cards.append(wrap_html(
        "amber", "组合 · TIS + SC", "08 / 10",
        "先加权，再中心化",
        "接 07/10：IS 权重过大常需截断（TIS, Truncated Importance Sampling），但截断会破坏零均值，必须对加权 score 重求中心。",
        """
        <div class="box grow-2" style="padding:22px 28px;">
          <div class="box-title" style="margin-bottom:8px;">式 12–13 · 截断权重 $w(v)=\\min(p_\\theta(v)/q(v),\\,c_{\\max})$（$c_{\\max}$ 为上限）</div>
          <div class="math-block sm" style="padding:4px 0;">$$m_w=\\sum_v q(v)w(v)s_\\theta(v),\\qquad \\widetilde u(a)=w(a)s_\\theta(a)-m_w$$</div>
          <div class="math-block xs" style="padding:4px 0;">$$\\ell_{w{\\rm SC}}=-\\operatorname{sg}(A)\\left[\\operatorname{sg}(w(a))\\log p_\\theta(a)-\\sum_v\\operatorname{sg}(q(v)w(v))\\log p_\\theta(v)\\right]$$</div>
          <div class="desc" style="margin-top:10px; font-size:21px; line-height:1.58;">
            <p>其中 $m_w$ 是加权 score 的 $q$-均值，$\\widetilde u(a)$ 是中心化后的加权 score，$\\ell_{w{\\rm SC}}$ 是对应代理损失。未裁剪时权重 $w=p_\\theta/q$，代入 $m_w=\\sum_v q w s_\\theta=\\sum_v p_\\theta s_\\theta$，由<strong>式 1</strong> 恰好为 $0$（完整 IS 自带零均值）。</p>
            <p><strong>但</strong>工程里为防梯度爆炸常做截断（<strong>TIS</strong>）或屏蔽重要性采样（<strong>MIS</strong>, Masked IS），此时 $q\\,w\\neq p_\\theta$ 导致 $m_w\\neq 0$、漂移卷土重来，<strong>因此</strong>必须先加权再减去 $m_w$（式 13）。</p>
          </div>
        </div>
        <div class="callout grow" style="background:#f9ece9; border-left-color:#b24334; padding:18px 26px; font-size:21.5px; line-height:1.6;">
          <div><strong style="color:#a33628;">不能写成 $w(a)[s_\\theta(a)-m_q]$！</strong><br>
          <strong>因为</strong>权重 $w(a)$ 随动作变化，先减 $m_q$ 再乘 $w(a)$ 通常无法让 $\\mathbb E_q[\\widetilde u]=0$；<strong>而且</strong>裁剪后 $\\sum_v q(v)w(v)\\neq 1$，式 8 中抵消 $\\log Z_\\theta$ 的前提不再成立，<strong>因此</strong>必须保留 $\\log p_\\theta$。</div>
        </div>
        <div class="box grow" style="padding:20px 28px;">
          <div class="box-title" style="margin-bottom:6px;">式 14 · 工程里的三份概率、两个概率比</div>
          <div class="math-block sm" style="padding:4px 0;">$$\\frac{p_\\theta}{q}=\\underbrace{\\frac{p_\\theta}{p_{\\rm old}}}_{\\text{PPO 多步更新移动}}\\cdot\\underbrace{\\frac{p_{\\rm old}}{q}}_{\\text{训推引擎差异}}$$</div>
          <div class="desc" style="margin-top:8px;font-size:21px; line-height:1.58;">$p_{\\rm old}$ 为本轮更新前 trainer 的旧策略概率；接入前需分清两策略/三策略路径，全词表求和的工程近似见 <strong>09/10</strong>。</div>
        </div>
        """,
        "martin-marek/score-centering · verl",
    ))

    # 09 / 10 — Engineering: how to obtain the center m_q
    cards.append(wrap_html(
        "plum", "工程难点 · 怎样拿到中心", "09 / 10",
        "全词表太贵，怎么近似？",
        "接 08/10：前面都要对全词表求和；128K 词表×32K 长度单条 FP32 概率表要 15.6 GiB。",
        """
        <div class="box grow" style="padding:20px 26px;">
          <div class="box-title" style="margin-bottom:6px;">方案 A · Alternative tokens（蒙特卡洛抽样 · 式 15）</div>
          <div class="math-block sm" style="padding:4px 0;">$$\\widehat m_q=\\frac{1}{K}\\sum_{k=1}^K s_\\theta(b_k),\\qquad b_1,\\dots,b_K\\stackrel{\\text{i.i.d.}}{\\sim} q$$</div>
          <div class="desc" style="margin-top:8px; font-size:21px; line-height:1.58;">
            $\\widehat m_q$ 是 $m_q$ 的抽样估计：同前缀额外独立同分布（i.i.d.）抽 $K$ 个对照词 $b_k$（不入轨迹）。<strong>因为</strong> $b_k$ 与主动作 $a$ 独立且同分布于 $q$，<strong>所以</strong> $\\mathbb E[\\widehat m_q]=m_q$（无偏），但有限个 $K$ 会带来采样方差；<strong>切忌</strong>用主动作 $a$ 充当对照词，否则 $s_\\theta(a)-s_\\theta(a)=0$ 会直接抹掉梯度。
          </div>
        </div>
        <div class="box grow-2" style="padding:20px 26px;">
          <div class="box-title" style="margin-bottom:6px;">方案 B · Top-$k$ 头部保真 + 尾部质量缩放（式 16–17，其中 $\\rho=Q_{\\rm tail}/P_{\\rm tail}$）</div>
          <div class="math-block xs" style="padding:4px 0;">$$m_{\\widehat q}=\\sum_{v\\in\\mathcal H}q(v)s_\\theta(v)+\\sum_{v\\in\\mathcal T}\\rho\\,p_\\theta(v)s_\\theta(v)=\\sum_{v\\in\\mathcal H}\\bigl(q(v)-\\rho\\, p_\\theta(v)\\bigr)s_\\theta(v)$$</div>
          <div class="hist-wrap" style="margin:10px 0 10px;">
            <div class="hist-box" style="flex:1.25; background:#f4ebf2; border:2px solid #70355b; padding:10px 12px;">
              <div class="hist-bars" style="height:50px;">
                <span style="width:22px;height:50px;background:#70355b;"></span>
                <span style="width:22px;height:38px;background:#884a72;"></span>
                <span style="width:22px;height:26px;background:#a2668d;"></span>
                <span style="width:22px;height:16px;background:#ba85a7;"></span>
              </div>
              <div style="text-align:left;">
                <div style="font-size:16.5px;font-weight:800;color:#70355b;">Top-$k$ 头部 $\\mathcal H$</div>
                <div style="font-size:14.5px;font-weight:700;color:#4f3546;margin-top:3px;">精确存 $q(v)$</div>
              </div>
            </div>
            <div class="hist-box" style="flex:1.15; background:#faf5ee; border:2px dashed #c5884a; padding:10px 12px;">
              <div class="hist-bars" style="height:50px;">
                <span style="width:16px;height:14px;background:#d9a673;"></span>
                <span style="width:16px;height:10px;background:#e2ba8e;"></span>
                <span style="width:16px;height:7px;background:#ebd0b0;"></span>
              </div>
              <div style="text-align:left;">
                <div style="font-size:16px;font-weight:800;color:#9a4b1e;">尾部 $\\mathcal T=\\mathcal V\\setminus\\mathcal H$</div>
                <div style="font-size:14.5px;font-weight:700;color:#6b4b32;margin-top:3px;">用 $\\rho\\,p_\\theta$ 补质量</div>
              </div>
            </div>
            <span class="flow-arrow" style="color:#70355b; align-self:center;">→</span>
            <div class="flow-node green" style="flex:0.75; display:flex; flex-direction:column; justify-content:center; padding:10px 6px;">
              <div class="fn-t" style="font-size:16.5px;">只对 $\\mathcal H$ 求和</div>
              <div class="fn-s">省显存且保质量</div>
            </div>
          </div>
          <div class="desc" style="font-size:20px; line-height:1.56;">
            其中 $Q_{\\rm tail},P_{\\rm tail}$ 为两边尾部总质量，$\\rho$ 为缩放比，$m_{\\widehat q}$ 为近似中心。我们在尾部用 $\\rho\\,p_\\theta$ 近似 $q$，又<strong>因为</strong>由<strong>式 1</strong> 知全词表 $\\sum_{v\\in\\mathcal V} p_\\theta(v)s_\\theta(v)=0$，<strong>所以</strong>尾部项 $\\sum_{v\\in\\mathcal T}\\rho\\,p_\\theta s_\\theta=-\\sum_{v\\in\\mathcal H}\\rho\\,p_\\theta s_\\theta$——由此折回只对头部 $\\mathcal H$ 求和（式 17）。反传时冻结系数 $q(v)-\\rho p_\\theta(v)$，绝不把头部重归一化到 1。
          </div>
        </div>
        <div class="callout grow" style="padding:16px 24px; font-size:20.5px; line-height:1.55;">
          <div><strong>残差公式（式 18）</strong>　$m_{\\widehat q}-m_q = Q_{\\rm tail}\\bigl(\\mathbb E_{p_{\\mathcal T}}[s_\\theta]-\\mathbb E_{q_{\\mathcal T}}[s_\\theta]\\bigr)$（$p_{\\mathcal T},q_{\\mathcal T}$ 为尾部内条件分布）。$\\rho\\neq 1$ 正在对齐总质量，误差仅来自<strong>尾部总质量 × 尾部内部形状差</strong>。</div>
        </div>
        """,
        "Score Centering · Top-k & Monte Carlo",
    ))

    # 10 / 10 — Exam / Review cheatsheet
    cards.append(wrap_html(
        "green", "考前速查 · 边界与复盘", "10 / 10",
        "四问三边界，记住就全懂",
        "收官复盘：串联 02–09 页核心结论，答清这四问，SC 公式与代码就不会写错。",
        """
        <div class="box grow" style="padding:20px 28px; justify-content:space-around;">
          <div class="qa-item">
            <div class="qa-q">Q1 | $p_\\theta$ 消掉了，为什么反向传播还走 trainer？（见 05/10）</div>
            <div class="qa-a">抵消只发生在 softmax 输出层（$\\widetilde s_z=e_a-q$）；最终参数梯度 $\\widetilde s_\\theta=J_\\theta^\\top(e_a-q)$ 仍经 trainer 自己的计算图回传到 $\\theta$，$q$ 全程冻结。</div>
          </div>
          <div class="qa-item">
            <div class="qa-q">Q2 | 为什么不能把中心项整个 <code>.detach()</code>？（见 06/10）</div>
            <div class="qa-a">中心项 $\\sum_v \\operatorname{sg}(q(v))\\log p_\\theta(v)$ 靠对 $\\log p_\\theta$ 求导才产生 $-m_q$；若整个 detach，导数为 0，中心化直接失效。</div>
          </div>
          <div class="qa-item">
            <div class="qa-q">Q3 | TIS + SC 为什么必须「先加权、再中心化」？（见 08/10）</div>
            <div class="qa-a">裁剪权重 $w$ 会破坏零均值；必须减去加权均值 $m_w=\\sum_v q w s_\\theta$，不能写成 $w(s_\\theta-m_q)$，且不能省去 $\\log Z_\\theta$。</div>
          </div>
          <div class="qa-item">
            <div class="qa-q">Q4 | Top-$k$ 近似为什么不能把头部重归一化到 1？（见 09/10）</div>
            <div class="qa-a">重归一化等于假装尾部质量 $Q_{\\rm tail}=0$；正确做法是用 $\\rho=Q_{\\rm tail}/P_{\\rm tail}$ 保留尾部总质量，再折回头部求和。</div>
          </div>
        </div>
        <div class="boundary-grid">
          <div class="boundary-card" style="padding:18px 18px;">
            <h4>边界 ① · 非完整 on-policy</h4>
            <p style="font-size:19px; line-height:1.54;">消漂移 $\\neq$ 消除全部 off-policy 偏差，强陈旧仍需 IS / KL / 同步。</p>
          </div>
          <div class="boundary-card" style="padding:18px 18px;">
            <h4>边界 ② · 不保证降方差</h4>
            <p style="font-size:19px; line-height:1.54;">减常数平移恢复零均值，但不保证单步随机梯度总方差一定下降。</p>
          </div>
          <div class="boundary-card" style="padding:18px 18px;">
            <h4>边界 ③ · 补不回截断支撑集</h4>
            <p style="font-size:19px; line-height:1.54;">采样截断丢掉的词无法靠 SC 补回；后续 RSC（Regularized Score Centering）加反向 KL 控距离。</p>
          </div>
        </div>
        """,
        "Score Centering · RSC (arXiv:2611.21791)",
    ))

    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    html_paths = []
    for idx, html in enumerate(cards, 1):
        hp = BUILD_DIR / f"card-{idx:02d}.html"
        hp.write_text(html, encoding="utf-8")
        html_paths.append(hp)
    print(f"Generated {len(html_paths)} HTML cards in {BUILD_DIR}")
    return html_paths


def render_cards(html_paths):
    for idx, hp in enumerate(html_paths, 1):
        png_path = BUILD_DIR / f"card-{idx:02d}.png"
        jpg_path = OUT_DIR / f"card-{idx:02d}.jpg"
        cmd = [
            CHROME,
            "--headless=new",
            "--disable-gpu",
            "--hide-scrollbars",
            "--force-device-scale-factor=1",
            "--window-size=960,1368",
            "--virtual-time-budget=5000",
            f"--screenshot={png_path}",
            hp.as_uri(),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run(
            ["sips", "--cropToHeightWidth", "1280", "960", "--cropOffset", "0", "0",
             "-s", "format", "jpeg", "-s", "formatOptions", "92", str(png_path), "--out", str(jpg_path)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        print(f"Rendered {jpg_path.name} ({jpg_path.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    paths = build_cards()
    if "--html-only" not in sys.argv:
        render_cards(paths)
