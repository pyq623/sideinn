#!/usr/bin/env python3
"""Import the native arXiv v1 figure assets and record their provenance.

Downloaded originals and the Figure 4 panel container are generated assets.
The container embeds unchanged SVG bytes, isolating each panel's SVG IDs.
"""
import argparse
import base64
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "swe-opd" / "originals"
BASE = "https://arxiv.org/html/2611.21020v1/"
ASSETS = [
    (1, "S3.F1", "OPD_online_offline_distillationv2.png"),
    (2, "S4.F2", "topk_ablation_wrap.svg"),
    (3, "S4.F3", "topk_diagnostics_row.svg"),
    (4, "S6.F4", "training_legend.svg"),
    (4, "S6.F4", "training_repetition.svg"),
    (4, "S6.F4", "training_entropy.svg"),
    (4, "S6.F4", "training_loss.svg"),
    (5, "S6.F5", "logratio_distribution_wrap.svg"),
    (6, "A2.F6", "probability_mechanism.svg"),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, help="Use previously downloaded native assets")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    records, raw = [], {}
    for number, anchor, name in ASSETS:
        if args.source_dir:
            data = (args.source_dir / name).read_bytes()
        else:
            with urlopen(BASE + name, timeout=60) as response:
                data = response.read()
        if name.endswith(".svg"):
            assert ET.fromstring(data).tag.endswith("svg"), name
        else:
            assert data.startswith(b"\x89PNG\r\n\x1a\n"), name
        (OUT / name).write_bytes(data)
        raw[name] = data
        records.append({"figure": number, "file": name, "url": BASE + name,
                        "paper_anchor": "https://arxiv.org/html/2611.21020v1#" + anchor,
                        "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)})
    # The native legend and three native panels remain unchanged inside data URIs.
    pieces = ['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="274" viewBox="0 0 1200 274" role="img" aria-labelledby="title desc">',
              '<title id="title">SWE-OPD 原论文图 4：GLM 训练动态</title>',
              '<desc id="desc">原始图例与三个原始 SVG 面板的本地组合：左为重复率，中为学生熵，右为训练 loss。橙色是 RKL，蓝色是 ST。面板未改绘。</desc>',
              '<rect width="1200" height="274" fill="white"/>']
    for name, x, y, w, h in [("training_legend.svg", 0, 0, 1200, 30),
                              ("training_repetition.svg", 0, 48, 392, 221),
                              ("training_entropy.svg", 404, 48, 392, 221),
                              ("training_loss.svg", 808, 48, 392, 221)]:
        encoded = base64.b64encode(raw[name]).decode("ascii")
        pieces.append(f'<image x="{x}" y="{y}" width="{w}" height="{h}" href="data:image/svg+xml;base64,{encoded}"/>')
    for label, x in [("(a)", 8), ("(b)", 412), ("(c)", 816)]:
        pieces.append(f'<text x="{x}" y="46" font-size="14" font-family="sans-serif">{label}</text>')
    pieces.append('</svg>')
    combined = "\n".join(pieces) + "\n"
    (OUT / "figure-4-training.svg").write_text(combined)
    manifest = {"paper": "SWE-OPD: On-Policy Distillation for Agentic Coding",
                "version": "arXiv:2611.21020v1", "authors": "Yuhang He et al.",
                "source_license": "arXiv.org perpetual non-exclusive license",
                "rights": "Original figures belong to the paper's rights holders; no relicensing is implied.",
                "purpose": "Attributed figure excerpts accompanying Chinese research commentary.",
                "assets": records,
                "figure_4_container": {"file": "figure-4-training.svg",
                    "description": "Unchanged native legend and three panel SVGs embedded as data URIs, arranged left to right.",
                    "sha256": hashlib.sha256(combined.encode()).hexdigest()}}
    (OUT / "sources.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print("Imported 6 paper figures (9 native assets), Figure 4 container, and SHA-256 provenance.")


if __name__ == "__main__":
    main()
