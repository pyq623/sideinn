"""Editable architecture diagrams for Qwen4-35B-A3B (official Qwen4 open-weight release)."""
from pathlib import Path
import json
import drawing
from drawing import Drawing

ROOT = Path(__file__).parent
OUT = ROOT / 'qwen4-35b-a3b'
SLUG = 'qwen4-35b-a3b'
FULL_C = json.loads((OUT / 'config.snapshot.json').read_text())
C = FULL_C['text_config']
V = FULL_C['vision_config']
S = json.loads((OUT / 'sources.json').read_text())
drawing.ROOT = OUT
GREEN, BLUE, PURPLE = '#edf3e7', '#e8eef6', '#eee3f2'
READ, WRITE, MOE = '#ffddb0', '#d9e9fa', '#f3dadd'
GOLD = '#fbefcf'
MUTED, TEAL = '#667783', '#246b79'


def notes(d, x, y, lines, size=14, gap=11):
    for i, line in enumerate(lines):
        d.text(x, y + i * (size + gap), line, size, anchor='start', color=MUTED)


def heading(d, subtitle, width):
    d.text(44, 52, 'Qwen4-35B-A3B 架构图', 31, 650, 'start', TEAL)
    d.text(44, 84, subtitle, 15, anchor='start', color=MUTED)
    d.text(width - 44, 48, 'Qwen4MoeForConditionalGeneration', 19, 600, 'end')
    d.text(width - 44, 78, '35B 主干（3B 激活）+ 20B N-gram + 2B MTP · 原生 1M 上下文', 14, anchor='end', color=MUTED)


def residual(d, x, y, w=116):
    d.box(x - w / 2, y - 15, w, 30, fill='white', r=3)
    step = (w - 36) / 3
    for i in range(4):
        d.circle(x - (w - 36) / 2 + i * step, y, '', 5.5)


def detail(d, x, y, kind, width=760, height=346):
    """One complete layer; GR Read already includes RMSNorm."""
    d.box(x, y, width, height, fill=BLUE if kind == 'QSA Layer' else GREEN, stroke='#91a3ac', r=18)
    d.text(x + 22, y + 30, kind, 20, 600, 'start')
    # Compact internal flow fits comfortably in left 545px; right 190px holds specs.
    rx, gx, hx, op = x + 92, x + 262, x + 364, x + 462
    y_bot, y_mid, y_top = y + 300, y + 190, y + 58
    for yy in (y_top, y_mid, y_bot):
        residual(d, rx, yy)
    for base, out, read_y, label in (
        (y_bot, y_mid, y_bot, 'Qwen Sparse Attn' if kind == 'QSA Layer' else 'Gated DeltaNet'),
        (y_mid, y_top, y + 142, 'MoE'),
    ):
        d.line(rx, base - 15, rx, out + 15, arrow=False)
        d.path(f'M{rx + 58 if base == y_bot else rx} {read_y} H{gx - 48}')
        d.box(gx - 48, read_y - 15, 96, 30, 'GR Read', READ, size=14, r=4)
        d.line(gx + 48, read_y, hx - 16, read_y)
        d.box(hx - 16, read_y - 15, 32, 30, '○', 'white', r=3)
        mid_op = (read_y + out) / 2
        d.path(f'M{hx + 16} {read_y} H{op} V{mid_op + 17}')
        d.box(op - 78, mid_op - 17, 156, 34, label, MOE if label == 'MoE' else '#f5f8ed', size=14, r=4)
        d.path(f'M{op} {mid_op - 17} V{out} H{hx + 16}')
        d.box(hx - 16, out - 15, 32, 30, '○', 'white', r=3)
        d.line(hx - 16, out, gx + 48, out)
        d.box(gx - 48, out - 15, 96, 30, 'GR Write', WRITE, size=14, r=4)
        d.line(gx - 48, out, rx + 58, out)
        d.path(f'M{rx} {read_y - 28} H{gx} V{out + 15}')
    d.text(rx, y + height - 12, 'Expanded Residual', 13, color=MUTED)
    d.text(hx + 48, y + height - 12, 'Hidden States', 13, color=MUTED)
    # Subtle divider before right spec column
    d.line(x + 556, y + 22, x + 556, y + height - 22, arrow=False, dash='3 4', color='#b5c4cc')


def moe_card(d, x, y, w, h):
    """Visual mini-diagram of MoE (256 routed -> Top-8 + 1 shared)."""
    d.box(x, y, w, h, fill='#fffaf6', stroke='#d8c5b8', r=16)
    d.text(x + 20, y + 30, 'MoE · 每层都有', 19, 600, 'start')
    d.text(x + 20, y + 52, 'SwiGLU（SiLU）· 256 选 8 + 1 共享专家', 13, anchor='start', color=MUTED)
    cx = x + w / 2
    lx = x + 110
    rx = x + w - 92
    # Bottom input
    d.box(cx - 102, y + 308, 204, 34, 'Hidden States (d = 2,048)', 'white', size=13, r=6)
    # Split lines up to Router & Shared Expert
    d.path(f'M{cx} {y + 308} V{y + 290} H{lx} V{y + 266}')
    d.path(f'M{cx} {y + 290} H{rx} V{y + 230}')
    # Left branch: Router -> Top-8 Routed Experts
    d.box(lx - 72, y + 230, 144, 36, 'Router · Top-8', GOLD, size=13, r=6)
    d.line(lx, y + 230, lx, y + 206)
    d.box(lx - 86, y + 136, 172, 70, '256 Routed Experts\n激活 8 个 · d_ff = 512', MOE, size=13, r=8)
    # Right branch: 1 Shared Expert
    d.box(rx - 74, y + 160, 148, 70, '1 Shared Expert\nd_ff = 512', '#f7e6ea', size=13, r=8)
    # Merge at +
    d.circle(cx, y + 108, '+', 12)
    d.path(f'M{lx} {y + 136} V{y + 108} H{cx - 12}')
    d.path(f'M{rx} {y + 160} V{y + 108} H{cx + 12}')
    d.line(cx, y + 96, cx, y + 80)
    d.text(cx, y + 74, '输出至 GR Write', 12, 600, color=TEAL)
    # Footer note
    d.text(x + 20, y + 365, '40 层全配 · router_aux_loss_coef = 0.001', 12.5, anchor='start', color=MUTED)
    d.text(x + 20, y + 384, '主干 35B · 每 token 激活约 3B（总权重 ~56.8B）', 12.5, anchor='start', color=MUTED)


def gr_and_aux_card(d, x, y, w, h):
    """Top: Gated Residual visual summary; Bottom: Vision Encoder & MTP Modules."""
    h1 = 224
    d.box(x, y, w, h1, fill='#f7fafb', stroke='#a9bbc3', r=16)
    d.text(x + 20, y + 30, 'Gated Residual（GR）', 19, 600, 'start', TEAL)
    d.text(x + 20, y + 52, 'hc_count = 4 条残差分支 · hc_lowrank = 256', 13, anchor='start', color=MUTED)
    # Compact flow inside GR card
    d.box(x + 20, y + 72, 100, 34, '4 分支流', 'white', size=13, r=6)
    d.line(x + 120, y + 89, x + 142, y + 89)
    d.box(x + 142, y + 72, 92, 34, 'GR Read', READ, size=13, r=6)
    d.line(x + 234, y + 89, x + 256, y + 89)
    d.box(x + 256, y + 72, 94, 34, 'Attn / MoE', '#f5f8ed', size=13, r=6)
    d.path(f'M{x + 303} {y + 106} V{y + 128} H{x + 234}')
    d.box(x + 142, y + 114, 92, 30, 'GR Write', WRITE, size=13, r=6)
    d.path(f'M{x + 142} {y + 129} H{x + 70} V{y + 106}')
    notes(d, x + 20, y + 166, [
        'GR Read 内含每分支 RMSNorm 与按元素门控',
        'GR Write 按分支标量门控加回 Expanded Residual',
        '不再额外串联 pre-normalization',
    ], 12.5, gap=9)

    y2 = y + h1 + 16
    h2 = h - h1 - 16
    d.box(x, y2, w, h2, fill='#f6f8fa', stroke='#c2ced5', r=16)
    d.text(x + 20, y2 + 29, '主干外模块（不计入 40 层）', 17, 600, 'start')
    d.box(x + 18, y2 + 44, w - 36, 48, fill='white', stroke='#c6d2d9', r=8)
    d.text(x + 30, y2 + 64, 'Vision Encoder（未展开）', 13.5, 600, 'start')
    d.text(x + 30, y2 + 83, '27 层 ViT · d=1,152 · 16 头 · patch 16 → 2,048', 12, anchor='start', color=MUTED)
    d.box(x + 18, y2 + 102, w - 36, 48, fill=GOLD, stroke='#d8c89c', r=8)
    d.text(x + 30, y2 + 122, 'MTP Modules（~2B · 多步训练）', 13.5, 600, 'start')
    d.text(x + 30, y2 + 141, '1 层 Hybrid Full Attn · 共享主干词表嵌入', 12, anchor='start', color=MUTED)


def replica():
    d = Drawing(1380, 1420, 'Qwen4-35B-A3B · 官方架构总览布局重绘')
    heading(d, '01 架构总览布局 · 沿用 Qwen4 官方双栏构图 · Hybrid Block ×10（40 层）· 数据流自下而上', 1380)
    cx = 190
    d.box(95, 134, 190, 44, 'MTP Modules', GOLD, size=17)
    d.box(705, 134, 225, 44, 'Prediction Head', GOLD, size=17)
    d.box(615, 220, 114, 32, 'GR Read', READ, size=16)
    d.box(800, 220, 36, 32, '○', 'white')
    d.path('M190 274 V236 H615')
    d.line(729, 236, 800, 236)
    d.line(818, 220, 818, 178)
    d.line(190, 236, 190, 178)
    d.box(100, 274, 180, 34, '…', 'white')
    for n in range(12):
        yy = 345 + n * 60
        qsa = n % 4 == 0
        d.box(100, yy, 180, 34, 'QSA Layer' if qsa else 'GDN Layer', BLUE if qsa else GREEN, size=16, r=3)
        d.line(cx, yy, cx, yy - 26 if n else 308)
    d.box(84, 572, 212, 248, fill='none', stroke='#8ba5b4', dash='6 5', r=0)
    d.path('M296 572 L450 286', False, dash='5 5')
    d.path('M296 820 L450 1150', False, dash='5 5')
    d.box(450, 286, 870, 864, fill='none', stroke='#8ba5b4', dash='6 5', r=0)
    d.text(1305, 277, 'Hybrid Block × L/4（L = 40 → ×10）', 16, 600, 'end')
    detail(d, 590, 318, 'QSA Layer', width=700, height=360)
    detail(d, 590, 738, 'GDN Layer', width=700, height=360)
    d.text(505, 510, '×1', 28, 600)
    d.text(505, 920, '×3', 28, 600)
    d.box(62, 1190, 256, 58, 'Vocabulary Embedding', PURPLE, size=17)
    d.line(cx, 1190, cx, 1039)
    d.box(445, 1190, 875, 58, 'N-gram Embedding Layer\n仅第 2 层 · 10M 基表（~20B 参数）', PURPLE, size=16)
    d.path('M445 1219 H350 V962 H280', color='#856396')
    d.text(cx, 1310, 'Input Tokens', 17)
    d.line(cx, 1288, cx, 1248)
    d.path('M190 1274 H880 V1248', color='#856396')
    notes(d, 44, 1355, [
        '沿用 Qwen4 官方双栏总览构图，按 Qwen4-35B-A3B 固定版本 config.json 适配；左栏省略号表示中间重复组。',
        'L = 40，Hybrid Block × L/4 = ×10（30 个 GDN Layer + 10 个 QSA Layer）；×N 表示结构重复，各层参数独立。未展开 Vision Encoder。',
    ], 14)
    return d.save(SLUG + '-replica.svg')


def stage(d, x, y, label, sub, fill, w=416, h=64):
    d.box(x, y, w, h, fill=fill, stroke='#99aeb7', r=9)
    d.text(x + w / 2, y + 26, label, 17, 600)
    d.text(x + w / 2, y + 48, sub, 13, color='#455763')


def improved():
    d = Drawing(1520, 1560, 'Qwen4-35B-A3B · 40 层完整展开与模块结构')
    heading(d, '02 完整层展开 · 40 层混合主干（30 GDN + 10 QSA）· 数据流自下而上', 1520)

    # ===== LEFT COLUMN (x=44..674, w=630): Balanced 40-layer end-to-end spine =====
    cx = 282
    # Top output heads
    d.box(68, 126, 236, 52, 'Prediction Head\nvocab 248,320 · untied', GOLD, size=14, r=8)
    d.box(384, 126, 266, 52, 'MTP Modules\n1 层 Hybrid Full Attn · ~2B', GOLD, size=14, r=8)
    d.box(220, 212, 124, 34, 'GR Read', READ, size=15, r=6)
    # Straight spine into GR Read -> Prediction Head; clean right branch to MTP Modules
    d.path(f'M{cx} 212 V196 H186 V178')
    d.path(f'M{cx} 266 H517 V178')
    d.text(517, 286, '辅助头，不计入 40 层', 12.5, color=MUTED)

    # Group 2-10 (Layers 5-40, x9)
    d.box(44, 304, 630, 276, fill='#fafcfd', stroke='#95adb8', dash='6 5', r=14)
    d.text(68, 336, '第 2–10 组 · 第 5–40 层', 20, 600, 'start')
    d.text(650, 335, '×9（36 层）', 15, 600, 'end', TEAL)
    stage(d, 74, 356, 'QSA Layer', '×1 · 每组第 4 层（16Q / 2KV · 微块索引）', BLUE, w=416, h=66)
    stage(d, 74, 464, 'GDN Layer', '×3 · 每组前 3 层（16QK / 32V · 线性递归）', GREEN, w=416, h=66)
    # Straight vertical spine arrows (NO detours!)
    d.line(cx, 356, cx, 246)
    d.line(cx, 464, cx, 422)
    d.bracket(526, 356, 530, '×9')
    d.text(650, 560, '每层均含 Attention + MoE，各自配备 GR', 13, anchor='end', color=MUTED)

    # Group 1 (Layers 1-4, single expanded group)
    d.box(44, 616, 630, 428, fill='#fafcfd', stroke='#95adb8', dash='6 5', r=14)
    d.text(68, 648, '第 1 组 · 第 1–4 层', 20, 600, 'start')
    d.text(650, 647, '×1（首组单列）', 15, 600, 'end', TEAL)
    stage(d, 74, 668, 'QSA Layer · 第 4 层', 'Qwen Sparse Attn + MoE', BLUE, w=416, h=64)
    stage(d, 74, 760, 'GDN Layer · 第 3 层', 'Gated DeltaNet + MoE', GREEN, w=416, h=64)
    stage(d, 74, 852, 'GDN Layer · 第 2 层', '唯一接入 N-gram Embedding Layer', PURPLE, w=416, h=64)
    stage(d, 74, 944, 'GDN Layer · 第 1 层', 'Gated DeltaNet + MoE', GREEN, w=416, h=64)
    # Straight vertical spine arrows through Group 1 -> Group 2-10
    d.line(cx, 668, cx, 530)
    d.line(cx, 760, cx, 732)
    d.line(cx, 852, cx, 824)
    d.line(cx, 944, cx, 916)

    # Bottom Embeddings side-by-side (zero cross-column spaghetti!)
    d.box(44, 1084, 300, 68, 'Vocabulary Embedding\nvocab 248,320 · d = 2,048', PURPLE, size=14, r=9)
    d.box(366, 1084, 308, 68, 'N-gram Embedding Layer\n10M 基表 · ~20B · 主机内存预取', PURPLE, size=14, r=9)
    # Vocabulary Embedding -> Layer 1 (clean L-step to cx)
    d.path(f'M194 1084 V1062 H{cx} V1008')
    # N-gram Embedding Layer -> Layer 2 (clean vertical rail along right edge of Group 1)
    d.path('M596 1084 V884 H490', color='#856396')
    d.text(606, 982, '仅', 13, 600, 'start', '#856396')
    d.text(606, 999, '第', 13, 600, 'start', '#856396')
    d.text(606, 1016, '2', 13, 600, 'start', '#856396')
    d.text(606, 1033, '层', 13, 600, 'start', '#856396')

    # Input Tokens box at bottom of left column
    d.box(144, 1198, 430, 56, 'Input Tokens\n原生 1,048,576（1M）上下文', 'white', stroke='#8da3ae', size=14, r=9)
    d.path('M359 1198 V1174 H194 V1152')
    d.path('M359 1174 H520 V1152', color='#856396')

    # ===== RIGHT COLUMN (x=716..1476, w=760): Module internals & visual cards =====
    d.text(716, 114, '完整层内部与核心模块展开', 19, 600, 'start', TEAL)
    detail(d, 716, 126, 'QSA Layer', width=760, height=346)
    d.text(1290, 160, '共 10 层', 16, 600, 'start', TEAL)
    notes(d, 1290, 190, [
        '16 Q / 2 KV (GQA 8:1)',
        'head_dim = 256',
        'Sigmoid Gate',
        'Partial RoPE 64 维',
        'Indexer 4Q / 1K',
        'micro-block ×4',
        '512 块 / 2,048 tok',
    ], 13, gap=13)

    detail(d, 716, 492, 'GDN Layer', width=760, height=346)
    d.text(1290, 526, '共 30 层', 16, 600, 'start', TEAL)
    notes(d, 1290, 556, [
        'QK 16 头 × 128',
        'V 32 头 × 128',
        'Conv kernel = 4',
        'SSM 状态 FP32',
        '固定大小线性记忆',
    ], 13, gap=15)

    # Bottom right: MoE visual diagram + Gated Residual / Auxiliary cards
    moe_card(d, 716, 858, 372, 396)
    gr_and_aux_card(d, 1106, 858, 370, 396)

    # ===== FULL-WIDTH BOTTOM STRIP: 40-layer index =====
    d.line(44, 1286, 1476, 1286, arrow=False, color='#dce4e8')
    d.text(44, 1320, '40 = (1 + 1 + 1 + 1) + (3 + 1) ×9', 21, 600, 'start', TEAL)
    d.text(1476, 1319, '绿色 GDN Layer（30 层）· 蓝色 QSA Layer（10 层）· 紫框 第 2 层接入 N-gram', 14, 400, 'end', MUTED)
    for i in range(40):
        row, col = divmod(i, 20)
        x = 44 + col * 72
        y = 1340 + row * 56
        d.box(x, y, 60, 42, str(i + 1).zfill(2), BLUE if (i + 1) % 4 == 0 else GREEN,
              stroke='#8b5c9e' if i == 1 else '#a2b1b9', r=5, size=15)
    notes(d, 44, 1484, [
        '30 个 GDN Layer + 10 个 QSA Layer = 40 个主干层；每层含 MoE。N-gram Embedding Layer（ple_layer_ids = [2]，ngram_size = 3，heads = 8，conv = 4）仅在第 2 层接入。',
        '依据 Qwen/Qwen4-35B-A3B 固定版本 config.json 与官方模型卡绘制；×N 表示结构重复，各层参数独立。',
    ], 13.5, gap=10)
    return d.save(SLUG + '-improved.svg')


def build():
    assert FULL_C['architectures'] == ['Qwen4MoeForConditionalGeneration']
    assert C['num_hidden_layers'] == 40 and C['hidden_size'] == 2048
    assert C['layer_types'] == (['linear_attention'] * 3 + ['full_attention']) * 10
    assert C['hc_count'] == 4 and C['hc_lowrank'] == 256
    assert C['ple_layer_ids'] == [2] and C['ngram_size'] == 3 and C['ngram_vocab_size_base'] == 10000000
    assert C['heads_per_ngram'] == 8 and C['ple_embed_dim'] == 2048 and C['ple_conv_kernel_size'] == 4
    assert C['num_experts'] == 256 and C['num_experts_per_tok'] == 8
    assert C['moe_intermediate_size'] == 512 and C['shared_expert_intermediate_size'] == 512
    assert C['num_attention_heads'] == 16 and C['num_key_value_heads'] == 2 and C['head_dim'] == 256
    assert C['indexer_n_heads'] == 4 and C['indexer_kv_heads'] == 1 and C['indexer_compress_ratio'] == 4 and C['indexer_budget'] == 2048
    assert C['linear_num_key_heads'] == 16 and C['linear_num_value_heads'] == 32 and C['linear_conv_kernel_dim'] == 4
    assert C['max_position_embeddings'] == 1048576 and C['vocab_size'] == 248320
    assert V['depth'] == 27 and V['hidden_size'] == 1152 and V['out_hidden_size'] == 2048
    t = (OUT / 'template.html').read_text()
    for key, value in {'REPLICA': replica(), 'IMPROVED': improved(), 'CONFIG': S['config'], 'REVISION': S['revision'][:12]}.items():
        t = t.replace('{{' + key + '}}', value)
    assert '{{' not in t
    (OUT / 'index.html').write_text(t)
    print('Built Qwen4-35B-A3B: 2 SVGs and HTML viewer')


if __name__ == '__main__':
    build()
