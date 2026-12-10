# -*- coding: utf-8 -*-
"""Build the four-minute report deck (docs/4分钟汇报PPT.pptx, 8 slides, 16:9).

Every number is read from the tracked paper assets: paper/numbers.tex macros and
results/figures/*.png (cn_training_curves, cn_gate, demo_cn, demo_mixed). Speaker
notes carry the timed script (0:00-4:00, ~950 chars, ~3:50 at 250 chars/min);
docs/4分钟汇报口播稿.md is regenerated from the notes by results/_extract_notes.py.
Each slide's bottom footnote cites the tracked table/json its numbers come from;
notes lead with the per-slide second budget (12/28/28/28/32/32/30/38 = 228 s).
Layout is verified by results/_check_ppt.py (PIL text metrics) - rebuild and
re-run that checker after any content change. Export PNG/PDF via PowerPoint COM:
  $pp = New-Object -ComObject PowerPoint.Application
  $deck = $pp.Presentations.Open(...); $slide.Export(png,'PNG',1600,900);
  $deck.SaveAs(pdf, 32)
"""
import math, os
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import qn

OUT = r'E:\项目作业\food_project\docs\4分钟汇报PPT.pptx'
FIG = r'E:\项目作业\food_project\results\figures'

PRIMARY = RGBColor(0x1F, 0x4E, 0x79)
ACCENT  = RGBColor(0xE8, 0x71, 0x0A)
GREEN   = RGBColor(0x2E, 0x7D, 0x32)
DARK    = RGBColor(0x26, 0x2B, 0x33)
GRAY    = RGBColor(0x5A, 0x62, 0x6E)
LIGHT   = RGBColor(0xEE, 0xF3, 0xF8)
LIGHT2  = RGBColor(0xF7, 0xF9, 0xFB)
WHITE   = RGBColor(0xFF, 0xFF, 0xFF)
RED     = RGBColor(0xB3, 0x26, 0x1E)

FONT = '微软雅黑'

def set_font(run, size=14, bold=False, color=DARK, name=FONT):
    f = run.font
    f.name = name; f.size = Pt(size); f.bold = bold
    f.color.rgb = color
    rPr = run._r.get_or_add_rPr()
    for tag in ('a:ea','a:cs'):
        e = rPr.find(qn(tag))
        if e is None:
            e = rPr.makeelement(qn(tag), {}); rPr.append(e)
        e.set('typeface', name)

def tx(slide, x, y, w, h, lines, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
        space_after=4, line_gap=1.12):
    """lines: list of segments; each segment is (text,size,bold,color) or list of such runs."""
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    first = True
    for seg in lines:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.alignment = align
        p.space_after = Pt(space_after)
        p.line_spacing = line_gap
        runs = seg if isinstance(seg, list) else [seg]
        for (t, s, b, c) in runs:
            r = p.add_run(); r.text = t; set_font(r, size=s, bold=b, color=c)
    return box

def rect(slide, x, y, w, h, fill=LIGHT, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08, lw=1.0):
    sp = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    sp.fill.solid(); sp.fill.fore_color.rgb = fill
    if line is None:
        sp.line.fill.background()
    else:
        sp.line.color.rgb = line; sp.line.width = Pt(lw)
    sp.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        try: sp.adjustments[0] = radius
        except Exception: pass
    sp.text_frame.word_wrap = True
    return sp

def card_text(sp, lines, anchor=MSO_ANCHOR.MIDDLE, pad=0.10):
    tf = sp.text_frame
    tf.word_wrap = True; tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(pad)
    tf.margin_top = tf.margin_bottom = Inches(0.04)
    first = True
    for seg in lines:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.alignment = PP_ALIGN.LEFT; p.space_after = Pt(2); p.line_spacing = 1.1
        runs = seg if isinstance(seg, list) else [seg]
        for (t, s, b, c) in runs:
            r = p.add_run(); r.text = t; set_font(r, size=s, bold=b, color=c)

def band(slide, kicker, title, num):
    bar = rect(slide, 0, 0, 13.333, 0.92, fill=PRIMARY, shape=MSO_SHAPE.RECTANGLE)
    tx(slide, 0.55, 0.09, 10.5, 0.74, [(kicker, 10.5, False, RGBColor(0xB8,0xCE,0xE4)),
       [(title, 22, True, WHITE)]], anchor=MSO_ANCHOR.MIDDLE, space_after=0, line_gap=1.04)
    tx(slide, 11.6, 0.26, 1.2, 0.42, [('%02d' % num, 15, True, RGBColor(0xB8,0xCE,0xE4))],
       align=PP_ALIGN.RIGHT, anchor=MSO_ANCHOR.MIDDLE)
    rect(slide, 0, 7.12, 13.333, 0.038, fill=ACCENT, shape=MSO_SHAPE.RECTANGLE)
    tx(slide, 11.0, 7.18, 1.8, 0.28, [('食堂菜品识别 · %d/8' % num, 9, False, GRAY)], align=PP_ALIGN.RIGHT, space_after=0, line_gap=1.0)

def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text

def footnote(slide, text):
    tx(slide, 0.55, 6.84, 10.3, 0.22, [(text, 8.5, False, GRAY)], space_after=0, line_gap=1.0)

def cjk_w(t):
    w = 0.0
    for ch in t:
        w += 1.0 if ord(ch) > 0x2E80 else 0.56
    return w

def est_lines(t, size_pt, box_in):
    per = size_pt / 72.0
    return max(1, math.ceil(cjk_w(t) * per / max(box_in - 0.2, 0.1)))

prs = Presentation()
prs.slide_width = Inches(13.333); prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]
def new(): return prs.slides.add_slide(BLANK)

# ================= S1 cover =================
s = new()
rect(s, 0, 0, 13.333, 0.14, fill=ACCENT, shape=MSO_SHAPE.RECTANGLE)
rect(s, 0, 7.36, 13.333, 0.14, fill=PRIMARY, shape=MSO_SHAPE.RECTANGLE)
tx(s, 0.9, 1.05, 11.5, 0.85, [('食堂菜品识别与热量估算', 38, True, PRIMARY)])
tx(s, 0.92, 2.02, 11.5, 0.5, [('从 241 类公开数据集到可部署的开集识别系统', 19, False, GRAY)])
tx(s, 0.92, 2.58, 11.5, 0.4, [('From CNFOOD-241 to a Deployed Open-Set Canteen Recognizer', 12.5, False, RGBColor(0x8A,0x93,0x9E))])
rect(s, 0.92, 3.18, 1.6, 0.045, fill=ACCENT, shape=MSO_SHAPE.RECTANGLE)
stats = [
  ('79.8 → 81.5%', '食堂 21 类 top-1', '3,858 张实拍测试 · 六视图融合'),
  ('+4.4 pt', '中文预训练增益', '两阶段受控对比，同一配方'),
  ('95.7%', '623 张网图外部集', '近重复筛查 + 人工复核'),
  ('5 组', '开集门控评测集', '覆盖代价 1.2 pt 换拒识'),
]
for i, (big, lab, sub) in enumerate(stats):
    x = 0.92 + i * 2.98
    c = rect(s, x, 3.62, 2.78, 1.62, fill=LIGHT, line=RGBColor(0xC9,0xD8,0xE6))
    card_text(c, [[(big, 21, True, PRIMARY)], [(lab, 12.5, True, DARK)], [(sub, 10, False, GRAY)]])
tx(s, 0.92, 6.02, 11.5, 0.4, [('汇报人：＿＿＿＿＿＿（提交前请填写）', 13, False, DARK)])
tx(s, 0.92, 6.55, 11.5, 0.4, [[('神经网络与深度学习 · 课程大作业汇报', 13, False, DARK),
   (' · 2026 年 12 月 · 约 4 分钟', 13, False, GRAY)]])
notes(s, '【12 秒】大家好。我汇报食堂菜品识别与热量估算：拍一张餐盘照片，系统返回菜名、置信度和热量区间。原理和结果，四分钟讲完。')

# ================= S2 task & challenges =================
s = new(); band(s, '任务', '01 · 要解决的问题', 2)
tx(s, 0.55, 1.08, 6.2, 0.4, [('系统要做什么', 16, True, PRIMARY)])
steps = [
  ('① 拍照', '手机手持、任意构图；餐盘可能只占画面一角，还可能是 HEIF'),
  ('② 识别 + 拒识', '给出 top-3 菜名与后验；菜单之外的输入主动拒答，不硬猜'),
  ('③ 热量区间', '按识别结果给 kcal 区间和份量控制，并声明是人群均值'),
]
for i, (h, b) in enumerate(steps):
    y = 1.55 + i * 1.72
    c = rect(s, 0.55, y, 6.2, 1.52, fill=LIGHT2, line=RGBColor(0xC9,0xD8,0xE6))
    card_text(c, [[(h, 15, True, PRIMARY)], [(b, 12.5, False, DARK)]])
tx(s, 7.15, 1.08, 5.6, 0.4, [('三个真实挑战', 16, True, ACCENT)])
chals = [
  ('开放世界', '模型总得给个答案：但食堂不止 21 道菜，还会拍到非食物'),
  ('小数据域', '食堂实拍只有 2.5 万张，风格跟网图差很多'),
  ('热量无真值', '照片看不出份量，给一个精确数字是假的，只能给区间'),
]
for i, (h, b) in enumerate(chals):
    y = 1.55 + i * 1.72
    c = rect(s, 7.15, y, 5.63, 1.52, fill=RGBColor(0xFD,0xF3,0xE7), line=RGBColor(0xE8,0xC9,0x9B))
    card_text(c, [[(h, 15, True, ACCENT)], [(b, 12.5, False, DARK)]])
footnote(s, '全部在本地运行，照片不用上传云端；支持手机 HEIF 照片')
notes(s, '【28 秒】要做的三件事：拍照、认菜并在没把握时拒答、给出热量区间。难在三点：菜单外还会出现别的菜；本校实拍只有两万五千张；照片看不出份量，所以只能报区间。')


# ================= S4 method I =================
s = new(); band(s, '原理', '02 · 系统怎么学：两阶段训练', 3)
flow = [
  ('通用图像预训练', '一个现成的图像识别底座', LIGHT, PRIMARY),
  ('① 先学中文菜', '15 万张中文菜图，学会区分 241 类', RGBColor(0xE8,0xF0,0xF7), PRIMARY),
  ('② 再学本校食堂菜', '1.9 万张食堂实拍，专门识别 20 道菜 + 其它', RGBColor(0xFD,0xF3,0xE7), ACCENT),
]
bw = 3.72; gap = 0.62
for i, (h, b, fill, lc) in enumerate(flow):
    x = 0.55 + i * (bw + gap)
    c = rect(s, x, 1.28, bw, 1.28, fill=fill, line=RGBColor(0xC9,0xD8,0xE6))
    card_text(c, [[(h, 14.5, True, lc)], [(b, 11.5, False, DARK)]])
    if i < 2:
        ar = rect(s, x + bw + 0.10, 1.72, 0.42, 0.40, fill=ACCENT, shape=MSO_SHAPE.RIGHT_ARROW)
tx(s, 0.55, 2.72, 12.2, 0.34, [('部署时再叠加三件事', 14.5, True, PRIMARY)])
comps = [
  ('多角度取平均', '同一张图看 6 个不同裁剪再平均：79.8% → 81.5%'),
  ('把置信度调到可信', '让模型说“90% 把握”时确实大约有 90% 对；这一步把估计误差从 11.5% 降到 2%'),
  ('五个模型投票', '5 个独立训练的模型投票，取平均结果'),
]
for i, (h, b) in enumerate(comps):
    x = 0.55 + i * 4.20
    c = rect(s, x, 3.16, 3.98, 1.46, fill=LIGHT2, line=RGBColor(0xC9,0xD8,0xE6))
    card_text(c, [[(h, 13.5, True, PRIMARY)], [(b, 11.5, False, DARK)]])
strip = rect(s, 0.55, 4.86, 12.23, 1.78, fill=RGBColor(0xE8,0xF0,0xF7), line=PRIMARY, lw=1.2)
card_text(strip, [
  [('公平对比（实验设计的关键）', 13.5, True, PRIMARY)],
  [('两次训练除了「学的类别 + 起点」之外，其它设置完全一样：', 12.5, False, DARK)],
  [('优化器、学习率、训练轮数、数据增广、批大小全部相同', 11.5, False, GRAY)],
  [('→ 测试集上多出的 4.4 个百分点，只能来自「先见过中文菜」', 12.5, True, ACCENT)],
], anchor=MSO_ANCHOR.TOP, pad=0.14)
footnote(s, '两阶段 run 表：results/tables/cn241_21.json / cn241_21_pre.json；训练细节见论文 §V-A')
notes(s, '【28 秒】训练分两步：先拿十五万张中文菜图练基础，再用一万九千张食堂实拍专练本校的菜。两次除了学的类别不同，其它设置全部一样，所以多出的 4.4 个百分点只能来自中文菜基础。部署时再加三件：一张图看六个裁剪取平均、把置信度校准到可信、五个模型投票。')

# ================= S5 method II =================
s = new(); band(s, '原理', '03 · 系统怎么拒答与报热量', 4)
tx(s, 0.55, 1.08, 6.7, 0.4, [('让系统知道什么时候不该答', 15, True, PRIMARY)])
gate_items = [
  ('1 域探针', '先看这张图整体像不像本校食堂的照片'),
  ('2 中文菜否决', '如果它很确信是菜单外的另一道中餐，就先别答'),
  ('3 catch-all 后验', '如果模型一直想说「这是其它中餐」，说明不在菜单里'),
  ('4 非食物门 + 包装检测', '菜单纸、空盘、包装盒，在报菜名前先拦下'),
]
y = 1.56
for h, b in gate_items:
    c = rect(s, 0.55, y, 6.7, 1.02, fill=LIGHT2, line=RGBColor(0xC9,0xD8,0xE6))
    card_text(c, [[(h, 13, True, PRIMARY), ('　', 13, False, DARK)], [(b, 11, False, DARK)]])
    y += 1.16
rule = rect(s, 0.55, 6.16, 6.7, 0.64, fill=RGBColor(0xFD,0xF3,0xE7), line=ACCENT, lw=1.2)
card_text(rule, [[('判决：五项全过才回答；否则说「不确定」', 12.5, True, ACCENT)],
  [('最高把握够高 + 看着像食堂 + 没有发现别的菜 + 不像其它中餐 + 不是杂物', 10.5, False, DARK)]])
tx(s, 7.55, 1.08, 5.25, 0.4, [('热量：给区间，不假装精确', 15, True, PRIMARY)])
en_cards = [
  ('点估计', '估算 = 每 100 克热量 × 估计份量', 1.05),
  ('区间', '在估算值上下浮动 15%；把握低时放宽到 25%', 1.05),
  ('界面示例', '酸辣土豆丝 · 95.1% 把握 · 150–210 千卡（可拖滑块调份量）', 1.05),
]
y = 1.56
for h, b, hh in en_cards:
    c = rect(s, 7.55, y, 5.25, hh, fill=LIGHT2, line=RGBColor(0xC9,0xD8,0xE6))
    card_text(c, [[(h, 13, True, PRIMARY), ('　', 13, False, DARK), (b, 12, False, DARK)]])
    y += hh + 0.16
decl = rect(s, 7.55, 5.06, 5.25, 1.74, fill=RGBColor(0xE8,0xF0,0xF7), line=PRIMARY, lw=1.2)
card_text(decl, [
  [('诚实声明', 13, True, PRIMARY)],
  [('每 100 克热量和份量都是人群平均值，不是对这张照片的测量；', 11.5, False, DARK)],
  [('界面上写明这一点；输出永远是区间，不是一个假精确的数字。', 11.5, False, DARK)],
])
footnote(s, '门控阈值在验证集拟合（results/tables/domain_gate_pre.json）；热量先验 = 公共食物成分表 kcal/100 g × 典型份量')
notes(s, '【28 秒】判断什么时候不该答：先看图像不像食堂，再看模型是不是很确信认出了菜单外的菜、总想说「其它中餐」，以及是不是菜单纸或空盘。五项都过才回答。热量用每 100 克热量乘估计份量，给一个上下浮动的区间，界面明说是人群平均值。')

# ================= S7 results II (canteen main) =================
s = new(); band(s, '结果', '04 · 中文预训练有效，另外三招没用', 5)
img_path = os.path.join(FIG, 'cn_training_curves.png')
s.shapes.add_picture(img_path, Inches(6.95), Inches(1.22), width=Inches(5.85))
tx(s, 6.95, 5.85, 5.85, 0.62, [[('图：上=中文预训练的增益曲线；下=三项干预', 10.5, False, GRAY)],
  [('（更多变化 / 平衡各类 / 难例加权）。纵轴是验证准确率，数字来自实际训练记录', 10.5, False, GRAY)]])
big = rect(s, 0.55, 1.22, 6.1, 1.55, fill=RGBColor(0xE9,0xF5,0xEA), line=GREEN, lw=1.4)
card_text(big, [[('75.4% → 79.8%　（多 4.4 个百分点）', 19, True, GREEN)],
  [('同样的训练方法，唯一差别是模型有没有先学过中文菜；前 5 名命中率 97.6%', 11.5, False, DARK)]])
curve = rect(s, 0.55, 2.95, 6.1, 1.62, fill=LIGHT2, line=RGBColor(0xC9,0xD8,0xE6))
card_text(curve, [[('曲线讲了什么', 13.5, True, PRIMARY)],
  [('第一轮就领先 9.9 个百分点（81.7% 对 71.8%），第八轮仍领先 5.2 个百分点', 11.5, False, DARK)],
  [('—— 优势一直都在；一张图看 6 个裁剪再平均，还能再涨到 81.5%', 11.5, False, DARK)]])
tx(s, 0.55, 4.75, 6.1, 0.32, [('三项干预全部为负结果（诚实报告）', 13.5, True, ACCENT)])
n_rows = [
  ('换一种练法', '测试准确率', '与基准相比'),
  ('更多图片变化', '79.9%', '+0.1'),
  ('让各类样本一样多', '77.7%', '−2.1'),
  ('让难例更重要', '79.8%', '±0.0'),
]
gt2 = s.shapes.add_table(4, 3, Inches(0.55), Inches(5.12), Inches(6.1), Inches(1.28)).table
for i, wdt in enumerate([2.7, 1.7, 1.7]):
    gt2.columns[i].width = Inches(wdt)
for r, row in enumerate(n_rows):
    gt2.rows[r].height = Inches(0.32)
    for c, val in enumerate(row):
        cell = gt2.cell(r, c)
        cell.fill.solid()
        cell.fill.fore_color.rgb = PRIMARY if r == 0 else (WHITE if r % 2 else RGBColor(0xFD,0xF3,0xE7))
        cell.margin_left = Inches(0.08); cell.margin_right = Inches(0.04)
        cell.margin_top = Inches(0.01); cell.margin_bottom = Inches(0.01)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        run = p.add_run(); run.text = val
        set_font(run, size=11, bold=(r == 0), color=WHITE if r == 0 else DARK)
tx(s, 0.55, 6.38, 6.1, 0.58, [[('第 4 轮以后三种办法都落在 ±0.5 个点的波动里：瓶颈不在训练方法，而在「其它中餐」这类边界', 10.5, False, DARK)],
  [('所以后面把精力放在「该不该答」上', 10.5, False, DARK)]], space_after=0, line_gap=1.04)
footnote(s, '曲线与干预对照读自入库 run 表 history 键：cn241_21 / _pre / _strong / _bal / _focal.json')
notes(s, '【32 秒】结果是食堂主线：先学中文菜，测试准确率从 75.4% 提到 79.8%，多 4.4 个百分点。曲线显示，第一步就开始领先，到最后还领先 5.2 个百分点，优势一直没消失。另外试了三种改进训练的办法，结果全都落在误差范围内——说明问题主要出在「其它中餐」这类边界上，下一步该做拒答。')

# ================= S8 results III (gate) =================
s = new(); band(s, '结果', '05 · 该拒答时拒答，代价多大', 6)
img_path = os.path.join(FIG, 'cn_gate.png')
s.shapes.add_picture(img_path, Inches(0.55), Inches(1.30), width=Inches(7.15))
tx(s, 0.55, 5.35, 7.15, 0.4, [[('六种输入上「敢不敢答」的比例——开闸门、关闸门是同一批图', 10.5, False, GRAY)]])
g_rows = [
  ('评测集', '开闸门', '关闸门'),
  ('本校食堂（学过的菜）', '90.3', '91.5'),
  ('验证划分', '92.0', '92.6'),
  ('15 道没学过的中餐', '16.1', '23.3'),
  ('非中餐的食物', '23.7', '27.2'),
  ('非食物', '5.2', '15.1'),
  ('16 组真实照片', '13.0', '18.0'),
]
gt = s.shapes.add_table(7, 3, Inches(8.0), Inches(1.30), Inches(4.78), Inches(0.52*7)).table
for i, wdt in enumerate([2.38, 1.2, 1.2]):
    gt.columns[i].width = Inches(wdt)
for r, row in enumerate(g_rows):
    gt.rows[r].height = Inches(0.52)
    for c, val in enumerate(row):
        cell = gt.cell(r, c)
        cell.fill.solid()
        cell.fill.fore_color.rgb = PRIMARY if r == 0 else (WHITE if r % 2 else LIGHT2)
        cell.margin_left = Inches(0.07); cell.margin_right = Inches(0.03)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        run = p.add_run(); run.text = val
        col = WHITE if r == 0 else (GREEN if c == 2 and r >= 3 else DARK)
        set_font(run, size=11.5 if r else 12, bold=(r == 0), color=col)
strip = rect(s, 0.55, 5.70, 12.23, 1.04, fill=RGBColor(0xE8,0xF0,0xF7), line=PRIMARY, lw=1.2)
card_text(strip, [[('代价和收益一起看：', 13, True, PRIMARY)],
  [('学过的菜只少答 1.2 个百分点，但没学过的中餐、非食物、真实照片的误答分别少了三成、六成多、近三成；', 11.5, False, DARK)],
  [('门槛只在验证集上定，不用测试集调——拒答能力是明码标价换来的', 11.5, False, DARK)]])
footnote(s, '六组接受率与阈值 0.352 读自 results/tables/domain_gate_pre.json（仅验证集拟合）')
notes(s, '【32 秒】这一页看拒答的代价和收益。开闸门后，菜单内的识别率只掉 1.2 个百分点；但遇到没学过的中餐、非食物，接受率分别降了三成和六成多。阈值只在验证集上定，不靠测试集调——拒答能力是明码标价换来的。')

# ================= S9 results IV (external + deploy) =================
s = new(); band(s, '部署', '06 · 没见过的菜与真实界面', 7)
s.shapes.add_picture(os.path.join(FIG, 'demo_cn.png'), Inches(6.75), Inches(1.22), width=Inches(6.0))
tx(s, 6.75, 5.68, 6.0, 0.6, [[('部署界面（食堂页）：top-3 后验 + 能量区间 + 份量控制 + 门控判决', 10.5, False, GRAY)]])
ext_cards = [
  ('96.8%', '623 张网图：84.4% 敢答，敢答的里面 96.8% 答对——换来源也不掉点', RGBColor(0xE9,0xF5,0xEA), GREEN, 1.42),
  ('通用性', '392 张名菜照片：92.1% 敢答，用来确认系统不只是背下了照片', LIGHT2, PRIMARY, 1.42),
  ('混合餐盘还没做好', '多种菜混一个盘子时，识别效果仍不理想——如实保留这个失败案例', RGBColor(0xFD,0xF3,0xE7), ACCENT, 1.42),
]
y = 1.22
for h, b, fill, lc, hh in ext_cards:
    c = rect(s, 0.55, y, 5.9, hh, fill=fill, line=RGBColor(0xC9,0xD8,0xE6))
    card_text(c, [[(h, 16, True, lc), ('　', 16, False, DARK)], [(b, 11, False, DARK)]])
    y += hh + 0.18
dep = rect(s, 0.55, 5.96, 5.9, 0.82, fill=RGBColor(0xE8,0xF0,0xF7), line=PRIMARY, lw=1.1)
card_text(dep, [[('部署：本地网页服务，一次请求约 68 毫秒', 11, False, DARK)],
  [('5 个模型投票 · 手机 HEIF 照片直读 · 一键打包 328 MB', 11, False, DARK)]])
footnote(s, '路由延迟读自 results/tables/tab_route.json（实测均值）；外部集见 cn_web20.json / cn_external.json')
notes(s, '【30 秒】在没见过的网图上，接受后有 96.8% 的准确率，说明换分布也不掉链子。界面把菜名、热量区间和是否可信放在一页。也要如实说：混合餐盘识别的 F1 只有 54.5，这是还没解决的短板。')

# ================= S10 summary =================
s = new(); band(s, '总结', '07 · 四点结论与不足', 8)
tx(s, 0.55, 1.10, 6.6, 0.4, [('四点贡献', 16, True, PRIMARY)])
contrib = [
  ('先学中文菜有用', '测试准确率高 4.4 个百分点；优势从第 1 轮保持到第 8 轮'),
  ('该拒答时会拒答', '少答菜单内的 1.2 个百分点，换来对陌生菜、非食物等 28–66% 的误答下降'),
  ('不美化失败', '三种看似合理的改进都无效，如实报告并据此改变方向'),
  ('热量只报区间', '按人群平均值估算，界面明示，不假装是个精确测量'),
]
y = 1.58
for h, b in contrib:
    c = rect(s, 0.55, y, 6.6, 1.18, fill=LIGHT2, line=RGBColor(0xC9,0xD8,0xE6))
    card_text(c, [[(h, 13.5, True, PRIMARY)], [(b, 11.5, False, DARK)]])
    y += 1.32
tx(s, 7.55, 1.10, 5.25, 0.4, [('可复现性', 16, True, GREEN)])
rep = rect(s, 7.55, 1.58, 5.25, 2.2, fill=RGBColor(0xE9,0xF5,0xEA), line=GREEN, lw=1.2)
card_text(rep, [
  [('论文数字全部由脚本生成（numbers.tex）', 12, False, DARK)],
  [('125 项自动化测试 · 数字分镜校验脚本', 12, False, DARK)],
  [('一键打包 328 MB · 9 页 IEEE 版论文', 12, False, DARK)],
  [('全部代码 / 数据清单 / 文档入库并推送', 12, False, DARK)],
])
tx(s, 7.55, 4.02, 5.25, 0.4, [('局限与下一步', 16, True, ACCENT)])
nxt = rect(s, 7.55, 4.50, 5.25, 2.30, fill=RGBColor(0xFD,0xF3,0xE7), line=ACCENT, lw=1.2)
card_text(nxt, [
  [('没学过的中餐只能认出 68.5% —— 最大的误差来源', 12, False, DARK)],
  [('多种菜混一盘时效果还不行', 12, False, DARK)],
  [('热量是先验区间，非对照片的测量', 12, False, DARK)],
  [('下一步：从照片估计份量 · 更强的拒答模型', 12, True, ACCENT)],
])
footnote(s, '全部数字可由 python scripts/make_paper_numbers.py 一键重算；125 项自动化测试通过')
notes(s, '【38 秒】总结四点：先学中文菜确实有用；把「什么时候不回答」当成正式指标；三种看似合理的改进其实没用，如实报告；热量只给区间，不装精确。不足是「其它中餐」这类召回率只有 68.5%，混合餐盘还不行，份量靠平均值。下一步想做份量的视觉估计和更强的拒答模型。汇报完毕，谢谢。')

prs.save(OUT)
print('saved', OUT, os.path.getsize(OUT), 'bytes', len(prs.slides.__iter__.__self__._sldIdLst), 'slides')

# ---- overflow estimate ----
def check(slide_idx, slide):
    issues = []
    for sh in slide.shapes:
        if not sh.has_text_frame: continue
        tf = sh.text_frame
        w_in = sh.width / 914400.0; h_in = sh.height / 914400.0
        total_h = 0.0; txts = []
        for p in tf.paragraphs:
            t = ''.join(r.text for r in p.runs)
            if not t: continue
            size = max((r.font.size.pt if r.font.size else 14) for r in p.runs) if p.runs else 14
            eff_w = w_in - 0.24
            need = est_lines(t, size, eff_w) * size * 1.18 / 72.0 + 0.04
            total_h += need; txts.append(t[:22])
        if total_h > h_in + 0.02 and txts:
            issues.append('S%d %s box %.2fx%.2f need %.2f: %s' % (slide_idx, sh.shape_type, w_in, h_in, total_h, txts[0]))
    return issues

all_issues = []
for i, sl in enumerate(prs.slides, 1):
    all_issues += check(i, sl)
print('overflow warnings:', len(all_issues))
for it in all_issues: print(' ', it)