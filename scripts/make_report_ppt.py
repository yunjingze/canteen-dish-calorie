# -*- coding: utf-8 -*-
"""Build the four-minute report deck (docs/4分钟汇报PPT.pptx, 10 slides, 16:9).

Every number is read from the tracked paper assets: paper/numbers.tex macros and
results/figures/*.png (cn_training_curves, cn_gate, demo_cn, demo_mixed). Speaker
notes carry the timed script (0:00-4:00, ~950 chars, ~3:50 at 250 chars/min);
docs/4分钟汇报口播稿.md is regenerated from the notes by results/_extract_notes.py.
Each slide's bottom footnote cites the tracked table/json its numbers come from;
notes lead with the per-slide second budget (12/25/25/30/25/25/30/25/25/18 = 240 s).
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
    tx(slide, 11.0, 7.18, 1.8, 0.28, [('食堂菜品识别 · %d/10' % num, 9, False, GRAY)], align=PP_ALIGN.RIGHT, space_after=0, line_gap=1.0)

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
notes(s, '【12 秒 · 0:00–0:12】大家好。我汇报食堂菜品识别与热量估算：拍一张餐盘照片，系统返回菜名、置信度和热量区间。原理和结果，四分钟讲完。')

# ================= S2 task & challenges =================
s = new(); band(s, 'PROBLEM', '01 · 任务与挑战', 2)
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
  ('开放世界', 'softmax 总会给出答案：食堂不止 21 道菜，还会拍到非食物、非中餐'),
  ('小数据域', '食堂实拍仅 2.5 万张，与 15 万张网图的风格差异巨大'),
  ('热量无真值', '照片里份量未知，任何点值都是假的，只能诚实给区间'),
]
for i, (h, b) in enumerate(chals):
    y = 1.55 + i * 1.72
    c = rect(s, 7.15, y, 5.63, 1.52, fill=RGBColor(0xFD,0xF3,0xE7), line=RGBColor(0xE8,0xC9,0x9B))
    card_text(c, [[(h, 15, True, ACCENT)], [(b, 12.5, False, DARK)]])
footnote(s, '全部推理在本地单机 FastAPI 服务完成，照片无需上传云端；输入支持 HEIF / 常见格式直读')
notes(s, '【25 秒 · 0:12–0:37】任务三步：拍照、识别加拒识、报热量区间。难点在三个边界：开放世界——softmax 总会给出答案，但食堂不止二十一道菜，还会拍到非食物；小数据域——实拍训练只有两万五千张；热量无真值——照片看不出份量。')

# ================= S3 data =================
s = new(); band(s, 'DATA', '02 · 数据与划分', 3)
rows = [
  ('数据集', '划分', '类别', '图片数'),
  ('CNFOOD-241 预训练', 'train / val / test', '241', '153,746 / 17,122 / 20,943'),
  ('食堂头（20 菜 + 桶）', 'train / val / test', '21', '18,817 / 2,214 / 3,858'),
  ('网图外部集（冻结）', 'test', '20', '623'),
  ('16 道名菜外部集（冻结）', 'test', '16', '392'),
]
tw = 7.1; th = 0.62 + 0.52*4
gt = s.shapes.add_table(5, 4, Inches(0.55), Inches(1.25), Inches(tw), Inches(th)).table
for i, wdt in enumerate([2.55, 1.75, 0.8, 2.0]):
    gt.columns[i].width = Inches(wdt)
for r, row in enumerate(rows):
    gt.rows[r].height = Inches(0.62 if r == 0 else 0.52)
    for c, val in enumerate(row):
        cell = gt.cell(r, c)
        cell.fill.solid()
        cell.fill.fore_color.rgb = PRIMARY if r == 0 else (WHITE if r % 2 else LIGHT2)
        cell.margin_left = Inches(0.08); cell.margin_right = Inches(0.04)
        cell.margin_top = Inches(0.02); cell.margin_bottom = Inches(0.02)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        run = p.add_run(); run.text = val
        set_font(run, size=11.5 if r else 12, bold=(r == 0), color=WHITE if r == 0 else DARK)
tx(s, 0.55, 1.25 + th + 0.14, tw, 0.75, [[('表内「冻结」= 从未参与任何训练 / 阈值拟合 / 调参决策', 10.5, False, GRAY)],
   [('（两层外部集只做最终评测，不参与早停与任何选择）', 10.5, False, GRAY)]])
right_cards = [
  ('「其它中餐」桶', '从 175 个剩余类每类取 ≤12 张（2,100 张训练）——让「菜单之外的菜」成为被显式训练的类别，硬错和诚实弃权变成两件可分开计数的事'),
  ('外部集筛查', '剔除拼图 / 水印 / 插图；MD5 精确去重 4 张 + dHash 汉明距离 ≤4 去近似 27 张；再逐张人工复核并改标'),
  ('西方基线与热量先验', 'Food-101 的 20 类子集 + 100 张食堂实拍做域偏移基线；每道菜配 kcal/100 g 与典型份量（公共食物成分表）'),
]
y = 1.25
for h, b in right_cards:
    hh = 1.62 if '桶' in h else 1.5
    c = rect(s, 7.95, y, 4.83, hh, fill=LIGHT2, line=RGBColor(0xC9,0xD8,0xE6))
    card_text(c, [[(h, 13.5, True, PRIMARY)], [(b, 11, False, DARK)]])
    y += hh + 0.22
footnote(s, '各层计数由目录清点写入 results/tables/split_counts.json → paper/numbers.tex（重跑不漂移）')
notes(s, '【25 秒 · 0:37–1:02】数据分四层。预训练用公开的 CNFOOD-241，约十九万张；食堂头是二十道菜加一个「其它中餐」桶——桶从剩余一百七十五类每类取不超过十二张，让菜单之外的菜成为显式训练的类，硬错和弃权分开统计。评测靠两个没见过的外部集：六百二十三张网图，加三百九十二张名菜集。')

# ================= S4 method I =================
s = new(); band(s, 'METHOD · 1/2', '03 · 实验原理（一）：两阶段受控训练', 4)
flow = [
  ('ImageNet 预训练', 'ResNet-18 · 11.19 M 参数 · 1.82 GMACs', LIGHT, PRIMARY),
  ('① 241 类中文预训练', '153,746 张 · 5 epoch → 测试 69.3%（top-5 91.5%）', RGBColor(0xE8,0xF0,0xF7), PRIMARY),
  ('② 21 类食堂头微调', '18,817 张 · 8 epoch → 测试 79.8%', RGBColor(0xFD,0xF3,0xE7), ACCENT),
]
bw = 3.72; gap = 0.62
for i, (h, b, fill, lc) in enumerate(flow):
    x = 0.55 + i * (bw + gap)
    c = rect(s, x, 1.28, bw, 1.28, fill=fill, line=RGBColor(0xC9,0xD8,0xE6))
    card_text(c, [[(h, 14.5, True, lc)], [(b, 11.5, False, DARK)]])
    if i < 2:
        ar = rect(s, x + bw + 0.10, 1.72, 0.42, 0.40, fill=ACCENT, shape=MSO_SHAPE.RIGHT_ARROW)
tx(s, 0.55, 2.72, 12.2, 0.34, [('部署组件：让一个分类头变成一个系统', 14.5, True, PRIMARY)])
comps = [
  ('六视图测试时融合', '3 种裁剪缩放 × 镜像 = 6 个后验取平均：79.8 → 81.5，top-5 98.1%'),
  ('温度校准', '温度在验证集上拟合（食堂 0.77 / 集成 0.63）；西方分支 ECE 0.115 → 0.020'),
  ('五模型集成', '不同数据种子 / 去重策略的 5 个头平均（部署开关可退回单模型）'),
]
for i, (h, b) in enumerate(comps):
    x = 0.55 + i * 4.20
    c = rect(s, x, 3.16, 3.98, 1.46, fill=LIGHT2, line=RGBColor(0xC9,0xD8,0xE6))
    card_text(c, [[(h, 13.5, True, PRIMARY)], [(b, 11.5, False, DARK)]])
strip = rect(s, 0.55, 4.86, 12.23, 1.78, fill=RGBColor(0xE8,0xF0,0xF7), line=PRIMARY, lw=1.2)
card_text(strip, [
  [('受控性（这是本项目的实验设计核心）', 13.5, True, PRIMARY)],
  [('两个阶段除了「标签空间 + 初始化」之外完全同配方：', 12.5, False, DARK)],
  [('AdamW（wd 5e-4）· head lr 1e-3 / backbone lr 2e-4 · cosine 退火 · batch 64 · label smoothing 0.1 · 混合精度 · 224×224', 11.5, False, GRAY)],
  [('→ 测试集上的 +4.4 pt 只能归因于「见过中文菜」，而不是配方差异', 12.5, True, ACCENT)],
], anchor=MSO_ANCHOR.TOP, pad=0.14)
footnote(s, '两阶段 run 表：results/tables/cn241_21.json / cn241_21_pre.json；训练细节见论文 §V-A')
notes(s, '【30 秒 · 1:02–1:32】原理一是两阶段受控训练：先在 241 类、十五万张中文菜上预训练五个 epoch，再换二十一类头微调八个 epoch。两阶段除标签空间和初始化外配方完全相同，所以测试集上四点四个点的增益只能归因于「见过中文菜」。部署侧再叠三件：六视图融合、温度校准、五模型集成。')

# ================= S5 method II =================
s = new(); band(s, 'METHOD · 2/2', '04 · 实验原理（二）：开集门控与热量区间', 5)
tx(s, 0.55, 1.08, 6.7, 0.4, [('门控：四个信号，阈值全部在验证集上拟合', 15, True, PRIMARY)])
gate_items = [
  ('1 域探针', '512 维池化特征上的逻辑回归，回答「是不是食堂域」——便宜、且不依赖 21 类分对'),
  ('2 中文菜否决', '116 类宽头把菜单类屏蔽后若高置信命中别的菜 → 扣下答案'),
  ('3 catch-all 后验', '第 21 类「其它中餐」概率高，本身就是菜单外的证据'),
  ('4 非食物门 + 包装检测', '菜单纸、空盘、包装盒在命名任何菜之前拦下'),
]
y = 1.56
for h, b in gate_items:
    c = rect(s, 0.55, y, 6.7, 1.02, fill=LIGHT2, line=RGBColor(0xC9,0xD8,0xE6))
    card_text(c, [[(h, 13, True, PRIMARY), ('　', 13, False, DARK)], [(b, 11, False, DARK)]])
    y += 1.16
rule = rect(s, 0.55, 6.16, 6.7, 0.64, fill=RGBColor(0xFD,0xF3,0xE7), line=ACCENT, lw=1.2)
card_text(rule, [[('判决：五个条件全部通过才回答', 12.5, True, ACCENT)],
  [('top-1 过阈 ∧ 域探针过阈 ∧ 否决未触发 ∧ catch-all 低 ∧ 辅助门通过', 10.5, False, DARK)]])
tx(s, 7.55, 1.08, 5.25, 0.4, [('热量区间：先验 × 份量，不装精确', 15, True, PRIMARY)])
en_cards = [
  ('点估计', 'Ê = k_c · m_c / 100　（kcal/100 g × 典型份量 g）', 1.05),
  ('区间', 'Ê × [1−s, 1+s]，s = 15%（置信 < 0.55 时放宽到 25%）', 1.05),
  ('界面示例', '酸辣土豆丝 · 后验 95.1% · 150–210 kcal（份量滑块可调）', 1.05),
]
y = 1.56
for h, b, hh in en_cards:
    c = rect(s, 7.55, y, 5.25, hh, fill=LIGHT2, line=RGBColor(0xC9,0xD8,0xE6))
    card_text(c, [[(h, 13, True, PRIMARY), ('　', 13, False, DARK), (b, 12, False, DARK)]])
    y += hh + 0.16
decl = rect(s, 7.55, 5.06, 5.25, 1.74, fill=RGBColor(0xE8,0xF0,0xF7), line=PRIMARY, lw=1.2)
card_text(decl, [
  [('诚实声明', 13, True, PRIMARY)],
  [('k_c 与 m_c 是人群平均值，不是对这张照片的测量；', 11.5, False, DARK)],
  [('界面上明示这一点，输出永远是区间而非点值。', 11.5, False, DARK)],
])
footnote(s, '门控阈值在验证集拟合（results/tables/domain_gate_pre.json）；热量先验 = 公共食物成分表 kcal/100 g × 典型份量')
notes(s, '【25 秒 · 1:32–1:57】原理二是让系统知道何时不该答。门控四个信号：域探针、宽头否决、「其它中餐」桶后验、非食物门；五条全过才回答，阈值只在验证集上拟合。热量用千卡密度乘典型份量得点估计，再按置信度放宽成区间，界面明示是人群均值而非对这张照片的测量。')

# ================= S6 results I (western baseline) =================
s = new(); band(s, 'RESULTS · 1/3', '05 · 结果（一）Food-101 基线：迁移值多少', 6)
rows = [
  ('设置', 'top-1', '备注'),
  ('从头训练', '66.0%', '同配方 12 epoch，无 ImageNet 初始化'),
  ('冻结 + 训练头', '89.7–90.5%', 'ImageNet 特征已足够好'),
  ('微调（最优 run）', '91.8%', '12 epoch；最长 24-epoch run 91.0%'),
  ('四种子复跑', '90.1%', '种子波动 < 1 pt —— 后面当噪声地板用'),
  ('MobileNetV3-Small', '81.9%', '1.54 M 参数 · 0.06 GMACs · CPU 9.0 ms'),
]
tw = 7.35; th = 0.56 + 0.52*5
gt = s.shapes.add_table(6, 3, Inches(0.55), Inches(1.28), Inches(tw), Inches(th)).table
for i, wdt in enumerate([2.5, 1.35, 3.5]):
    gt.columns[i].width = Inches(wdt)
for r, row in enumerate(rows):
    gt.rows[r].height = Inches(0.56 if r == 0 else 0.52)
    for c, val in enumerate(row):
        cell = gt.cell(r, c)
        cell.fill.solid()
        cell.fill.fore_color.rgb = PRIMARY if r == 0 else (WHITE if r % 2 else LIGHT2)
        cell.margin_left = Inches(0.08); cell.margin_right = Inches(0.04)
        cell.margin_top = Inches(0.01); cell.margin_bottom = Inches(0.01)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        run = p.add_run(); run.text = val
        set_font(run, size=11.5 if r else 12, bold=(r == 0 or (r in (1,3) and c == 1)),
                 color=WHITE if r == 0 else DARK)
r_cards = [
  ('+24.5 pt', '迁移学习：66.0 → 91.8（同预算下的受控差值）', RGBColor(0xE9,0xF5,0xEA), GREEN),
  ('ECE 0.115 → 0.020', '温度校准（T ≈ 0.72）：先验正确性可被信任', LIGHT2, PRIMARY),
  ('71.4%', '100 张食堂实拍：域偏移真实存在（训练域 91+）', RGBColor(0xFD,0xF3,0xE7), ACCENT),
]
y = 1.28
for h, b, fill, lc in r_cards:
    c = rect(s, 8.15, y, 4.63, 1.38, fill=fill, line=RGBColor(0xC9,0xD8,0xE6))
    card_text(c, [[(h, 17, True, lc)], [(b, 11.5, False, DARK)]])
    y += 1.56
strip = rect(s, 8.15, 5.84, 4.63, 0.92, fill=RGBColor(0xE8,0xF0,0xF7), line=PRIMARY, lw=1.0)
card_text(strip, [[('这条分支的价值：', 12, True, PRIMARY)],
  [('噪声地板、校准流程、复杂度度量全部在这里建立，随后平移到食堂主线', 10.5, False, DARK)]])
footnote(s, '四种子与基线 run 记录入库（results/runs/）；ECE / 温度校准见 calibration.json')
notes(s, '【25 秒 · 1:57–2:22】结果一，西方基线回答「迁移值多少」：同预算下从头训练只有百分之六十六，微调到九十一点八，差二十四个点；四种子波动小于一个点。温度校准把 ECE 从零点一一五压到零点零二。注意一百张实拍只有七十一——域偏移真实存在。')

# ================= S7 results II (canteen main) =================
s = new(); band(s, 'RESULTS · 2/3', '06 · 结果（二）：预训练增益与三项负结果', 7)
img_path = os.path.join(FIG, 'cn_training_curves.png')
s.shapes.add_picture(img_path, Inches(6.95), Inches(1.22), width=Inches(5.85))
tx(s, 6.95, 5.85, 5.85, 0.62, [[('图：上=中文预训练的增益曲线；下=三项干预', 10.5, False, GRAY)],
  [('（强增广 / 类平衡 / focal）。纵轴 = 验证 top-1，数字读自入库 run 表', 10.5, False, GRAY)]])
big = rect(s, 0.55, 1.22, 6.1, 1.55, fill=RGBColor(0xE9,0xF5,0xEA), line=GREEN, lw=1.4)
card_text(big, [[('75.4 → 79.8　（+4.4 pt）', 21, True, GREEN)],
  [('同一配方、同一天跑，唯一变量是初始化是否见过中文菜；top-5 97.6%', 11.5, False, DARK)]])
curve = rect(s, 0.55, 2.95, 6.1, 1.62, fill=LIGHT2, line=RGBColor(0xC9,0xD8,0xE6))
card_text(curve, [[('曲线讲了什么', 13.5, True, PRIMARY)],
  [('第 1 个 epoch：81.7 对 71.8，领先 9.9 pt；第 8 个 epoch 仍领先 5.2 pt', 11.5, False, DARK)],
  [('—— 增益从头到尾都在，收窄但从不闭合；六视图融合再 +1.6 → 81.5 / top-5 98.1', 11.5, False, DARK)]])
tx(s, 0.55, 4.75, 6.1, 0.32, [('三项干预全部为负结果（诚实报告）', 13.5, True, ACCENT)])
n_rows = [
  ('干预（同一配方重跑）', '测试 top-1', '对照差'),
  ('更强增广', '79.9', '+0.1'),
  ('类平衡采样', '77.7', '−2.1'),
  ('focal loss', '79.8', '±0.0'),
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
tx(s, 0.55, 6.40, 6.1, 0.44, [[('epoch 4 之后全部落进 ±0.5 pt 的种子噪声 → 误差不在优化器，而在类内方差', 10.5, False, DARK)],
  [('与桶的边界 —— 这决定了后面的功夫花在门控而不是炼丹', 10.5, False, DARK)]], space_after=0, line_gap=1.04)
footnote(s, '曲线与干预对照读自入库 run 表 history 键：cn241_21 / _pre / _strong / _bal / _focal.json')
notes(s, '【30 秒 · 2:22–2:52】结果二是食堂主线。七十五点四到七十九点八，加四点四个点。曲线更说明问题：预训练模型从第一个 epoch 就领先九点九个点，八个 epoch 后仍领先五点二——增益不消失也不闭合。三项干预全是负结果：强增广、类平衡、focal 落在种子噪声内，说明误差不在优化而在桶的边界，后续功夫因此花在门控上。')

# ================= S8 results III (gate) =================
s = new(); band(s, 'RESULTS · 3/3', '07 · 结果（三）：开集门控的覆盖与拒识', 8)
img_path = os.path.join(FIG, 'cn_gate.png')
s.shapes.add_picture(img_path, Inches(0.55), Inches(1.30), width=Inches(7.15))
tx(s, 0.55, 5.35, 7.15, 0.4, [[('六个评测集上的接受率（%）—— ON = 开闸门，OFF = 关闸门对照，同一批图', 10.5, False, GRAY)]])
g_rows = [
  ('评测集', '开闸门', '关闸门'),
  ('食堂 test（域内）', '90.3', '91.5'),
  ('验证划分', '92.0', '92.6'),
  ('15 道未见中餐', '16.1', '23.3'),
  ('非中餐食物', '23.7', '27.2'),
  ('非食物', '5.2', '15.1'),
  ('16 组实拍', '13.0', '18.0'),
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
card_text(strip, [[('代价与收益放在同一张表里：', 13, True, PRIMARY)],
  [('域内覆盖只损失 1.2 pt（90.3 对 91.5），换来未见中餐 −31%、非食物 −66%、实拍 −28% 的接受率；', 11.5, False, DARK)],
  [('阈值 0.352 在验证集拟合，从不在测试集上调 —— 拒识是明码标价买来的', 11.5, False, DARK)]])
footnote(s, '六组接受率与阈值 0.352 读自 results/tables/domain_gate_pre.json（仅验证集拟合）')
notes(s, '【25 秒 · 2:52–3:17】门控结果看六个评测集。域内覆盖只损失一点二个点，换来未见中餐接受率从二十三点三压到十六点一、非食物从十五点一压到五点二。花一点二的覆盖，买三到六成的域外压制；阈值只在验证集拟合——拒识是明码标价买来的。')

# ================= S9 results IV (external + deploy) =================
s = new(); band(s, 'DEPLOYMENT', '08 · 结果（四）：外部集与部署系统', 9)
s.shapes.add_picture(os.path.join(FIG, 'demo_cn.png'), Inches(6.75), Inches(1.22), width=Inches(6.0))
tx(s, 6.75, 5.68, 6.0, 0.6, [[('部署界面（食堂页）：top-3 后验 + 能量区间 + 份量控制 + 门控判决', 10.5, False, GRAY)]])
ext_cards = [
  ('95.7%', '623 张网图外部集：接受 84.4%，接受后 96.8% —— 未见分布上不掉点', RGBColor(0xE9,0xF5,0xEA), GREEN, 1.42),
  ('88.5%', '392 张 16 道名菜（与菜单仅 1 类重叠）：接受 92.1%，仅作 sanity check', LIGHT2, PRIMARY, 1.42),
  ('F1 54.5', '混合餐盘 40 类检测：如实保留失败案例（华夫饼/薯条混淆、牛排误检）', RGBColor(0xFD,0xF3,0xE7), ACCENT, 1.42),
]
y = 1.22
for h, b, fill, lc, hh in ext_cards:
    c = rect(s, 0.55, y, 5.9, hh, fill=fill, line=RGBColor(0xC9,0xD8,0xE6))
    card_text(c, [[(h, 16, True, lc), ('　', 16, False, DARK)], [(b, 11, False, DARK)]])
    y += hh + 0.18
dep = rect(s, 0.55, 5.96, 5.9, 0.82, fill=RGBColor(0xE8,0xF0,0xF7), line=PRIMARY, lw=1.1)
card_text(dep, [[('部署：FastAPI + Web UI · 食堂 tab 68 ms/请求（单模型 tab 34 ms）', 11, False, DARK)],
  [('五模型集成 · 部署头含米饭类（22 类）· HEIF 直读 · 一键打包 328 MB', 11, False, DARK)]])
footnote(s, '路由延迟读自 results/tables/tab_route.json（实测均值）；外部集见 cn_web20.json / cn_external.json')
notes(s, '【25 秒 · 3:17–3:42】外部集：六百二十三张网图，接受率八十四点四，接受之后准确率九十六点八——没见过的分布上不掉点。界面一页给出菜名、热量区间和门控判决，食堂 tab 单次请求六十八毫秒，支持 HEIF 直读。混合餐盘 F1 只有五十四点五，如实保留失败案例。')

# ================= S10 summary =================
s = new(); band(s, 'SUMMARY', '09 · 总结与展望', 10)
tx(s, 0.55, 1.10, 6.6, 0.4, [('四点贡献', 16, True, PRIMARY)])
contrib = [
  ('受控两阶段', '中文预训练 +4.4 pt；每个 epoch 领先 9.9 → 5.2 pt，增益不闭合'),
  ('开集门控 = 一等公民', '五组评测同表报告代价与收益：1.2 pt 覆盖换 28–66% 域外压制'),
  ('负结果如实报告', '强增广 / 类平衡 / focal 全在噪声内 → 误差定位在桶边界与类内方差'),
  ('热量区间诚实', 'kcal 先验 × 份量 → 区间；界面明示人群均值，输出永非点值'),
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
  [('「其它中餐」桶召回仅 68.5% —— 最大单一误差源', 12, False, DARK)],
  [('混合餐盘 F1 54.5 —— 多菜分割仍是短板', 12, False, DARK)],
  [('热量是先验区间，非对照片的测量', 12, False, DARK)],
  [('下一步：份量的视觉估计 · 更强的开集头部', 12, True, ACCENT)],
])
footnote(s, '全部数字可由 python scripts/make_paper_numbers.py 一键重算；125 项自动化测试通过')
notes(s, '【18 秒 · 3:42–4:00】总结四点：受控的两阶段、与准确率同表报告的门控、如实的负结果、区间化的热量。局限是桶召回六十八点五、混合餐盘 F1 五十四点五、份量靠先验。汇报完毕，谢谢。')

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