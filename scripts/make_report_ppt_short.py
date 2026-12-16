# -*- coding: utf-8 -*-
"""Build a concise 8-slide project report deck (docs/项目汇报PPT.pptx, 16:9).

Structure: cover -> task/flow -> algorithm principle -> what was done ->
comparison -> confusion matrix -> screenshots/examples -> summary.
Speaker notes carry a five-minute timing plan.
"""
import os, math
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import qn

OUT = r'E:\项目作业\food_project\docs\项目汇报PPT.pptx'
FIG = r'E:\项目作业\food_project\results\figures'

PRIMARY = RGBColor(0x1F, 0x4E, 0x79)
ACCENT  = RGBColor(0xE8, 0x71, 0x0A)
GREEN   = RGBColor(0x2E, 0x7D, 0x32)
DARK    = RGBColor(0x26, 0x2B, 0x33)
GRAY    = RGBColor(0x5A, 0x62, 0x6E)
LIGHT   = RGBColor(0xEE, 0xF3, 0xF8)
LIGHT2  = RGBColor(0xF7, 0xF9, 0xFB)
WHITE   = RGBColor(0xFF, 0xFF, 0xFF)
WARM    = RGBColor(0xFD, 0xF3, 0xE7)
LINE    = RGBColor(0xC9, 0xD8, 0xE6)
FONT = '微软雅黑'

def set_font(run, size=14, bold=False, color=DARK, name=FONT):
    f = run.font
    f.name = name; f.size = Pt(size); f.bold = bold
    f.color.rgb = color
    rPr = run._r.get_or_add_rPr()
    for tag in ('a:ea', 'a:cs'):
        e = rPr.find(qn(tag))
        if e is None:
            e = rPr.makeelement(qn(tag), {}); rPr.append(e)
        e.set('typeface', name)

def tx(slide, x, y, w, h, lines, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, space_after=4, line_gap=1.10):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    first = True
    for seg in lines:
        p = tf.paragraphs[0] if first else tf.add_paragraph(); first = False
        p.alignment = align; p.space_after = Pt(space_after); p.line_spacing = line_gap
        runs = seg if isinstance(seg, list) else [seg]
        for (t, s, b, c) in runs:
            r = p.add_run(); r.text = t; set_font(r, size=s, bold=b, color=c)
    return box

def rect(slide, x, y, w, h, fill=LIGHT, line_color=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08, lw=1.0):
    sp = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    sp.fill.solid(); sp.fill.fore_color.rgb = fill
    if line_color is None:
        sp.line.fill.background()
    else:
        sp.line.color.rgb = line_color; sp.line.width = Pt(lw)
    sp.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        try: sp.adjustments[0] = radius
        except Exception: pass
    sp.text_frame.word_wrap = True
    return sp

def card(sp, lines, anchor=MSO_ANCHOR.MIDDLE, pad=0.12):
    tf = sp.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(pad)
    tf.margin_top = tf.margin_bottom = Inches(0.04)
    first = True
    for seg in lines:
        p = tf.paragraphs[0] if first else tf.add_paragraph(); first = False
        p.alignment = PP_ALIGN.LEFT; p.space_after = Pt(2); p.line_spacing = 1.10
        runs = seg if isinstance(seg, list) else [seg]
        for (t, s, b, c) in runs:
            r = p.add_run(); r.text = t; set_font(r, size=s, bold=b, color=c)

def band(slide, kicker, title, page):
    rect(slide, 0, 0, 13.333, 0.92, fill=PRIMARY, shape=MSO_SHAPE.RECTANGLE)
    tx(slide, 0.55, 0.09, 10.8, 0.74, [(kicker, 10.5, False, RGBColor(0xB8,0xCE,0xE4)), [(title, 22, True, WHITE)]], anchor=MSO_ANCHOR.MIDDLE, space_after=0, line_gap=1.04)
    tx(slide, 11.5, 0.26, 1.3, 0.42, [('%02d' % page, 15, True, RGBColor(0xB8,0xCE,0xE4))], align=PP_ALIGN.RIGHT, anchor=MSO_ANCHOR.MIDDLE)
    rect(slide, 0, 7.12, 13.333, 0.038, fill=ACCENT, shape=MSO_SHAPE.RECTANGLE)
    tx(slide, 10.6, 7.18, 2.2, 0.28, [('项目汇报 · %d/8' % page, 9, False, GRAY)], align=PP_ALIGN.RIGHT, space_after=0, line_gap=1.0)

def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text

def picture(slide, name, x, y, w):
    p = slide.shapes.add_picture(os.path.join(FIG, name), Inches(x), Inches(y), width=Inches(w))
    p.line.color.rgb = LINE; p.line.width = Pt(0.75)
    return p

def table(slide, x, y, w, rows, col_widths, row_h=0.45, font_size=10.5, header_size=11, align_center_cols=()):
    rn, cn = len(rows), len(rows[0])
    shape = slide.shapes.add_table(rn, cn, Inches(x), Inches(y), Inches(w), Inches(row_h * rn))
    tbl = shape.table
    for i, cw in enumerate(col_widths):
        tbl.columns[i].width = Inches(cw)
    for r in range(rn):
        tbl.rows[r].height = Inches(row_h)
        for c in range(cn):
            cell = tbl.cell(r, c)
            cell.fill.solid()
            cell.fill.fore_color.rgb = PRIMARY if r == 0 else (WHITE if r % 2 else LIGHT2)
            cell.margin_left = Inches(0.08); cell.margin_right = Inches(0.04)
            cell.margin_top = Inches(0.02); cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame; tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if (r == 0 or c in align_center_cols) else PP_ALIGN.LEFT
            run = p.add_run(); run.text = str(rows[r][c])
            set_font(run, size=header_size if r == 0 else font_size, bold=(r == 0 or c == 0), color=WHITE if r == 0 else DARK)
    return shape

prs = Presentation()
prs.slide_width = Inches(13.333); prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]
def new(): return prs.slides.add_slide(BLANK)

# ================= S1 cover =================

s = new()
rect(s, 0, 0, 13.333, 0.14, fill=ACCENT, shape=MSO_SHAPE.RECTANGLE)
rect(s, 0, 7.36, 13.333, 0.14, fill=PRIMARY, shape=MSO_SHAPE.RECTANGLE)
tx(s, 0.9, 1.05, 11.6, 0.9, [('校园食堂菜品识别与热量区间估算', 38, True, PRIMARY)])
tx(s, 0.92, 2.02, 11.6, 0.5, [('基于单张菜品图像的识别、开放集判定与热量区间估计', 19, False, GRAY)])
tx(s, 0.92, 2.62, 11.6, 0.4, [('ResNet18 · 多标签检测 · 开放集识别 · 本地部署', 12.5, False, RGBColor(0x8A,0x93,0x9E))])
rect(s, 0.92, 3.22, 1.6, 0.045, fill=ACCENT, shape=MSO_SHAPE.RECTANGLE)
stats = [
    ('5 个入口', '单菜 / 食堂 / 混合盘 / 托盘 / 116 类', '统一网页入口'),
    ('94.4%', '西餐单菜集成测试准确率', '六视图 + 5 模型 + 温度校准'),
    ('79.8%', '食堂 21 类 Top-1', 'Top-5 98.1% · 3,858 张测试'),
    ('59.8', '混合盘 plate-F1', '41 类多标签检测 + 后处理'),
]
for i, (big, lab, sub) in enumerate(stats):
    x = 0.92 + i * 2.98
    c = rect(s, x, 3.68, 2.78, 1.66, fill=LIGHT, line_color=LINE)
    card(c, [[(big, 21, True, PRIMARY)], [(lab, 12, True, DARK)], [(sub, 10, False, GRAY)]])
tx(s, 0.92, 5.95, 11.6, 0.4, [('汇报人：李昕泽 · 202400390048', 14, True, DARK)])
tx(s, 0.92, 6.44, 11.6, 0.4, [('山东大学人工智能学院 · 人工智能专业　|　神经网络与深度学习课程大作业　|　2026 年 12 月', 12, False, GRAY)])
notes(s, '【约 15 秒】各位老师好，我是李昕泽。本课题围绕校园食堂菜品识别与热量区间估计展开：输入单张菜品图像，系统输出菜名、Top-3 候选及热量区间，并对不在菜单内的样本进行拒识。下面从研究任务、算法原理、关键实现、对比实验与混淆矩阵五个方面进行汇报。')

# ================= S2 task and flow =================

s = new(); band(s, 'PROJECT OVERVIEW', '01 · 研究任务与系统方案', 2)
tx(s, 0.55, 1.10, 3.5, 0.35, [('三个核心问题', 15, True, PRIMARY)])
steps = [
    ('① 菜品识别', 'Top-3 类别及后验概率'),
    ('② 可信度判定', '清单内 / 清单外 / 非食物 → 拒识'),
    ('③ 热量估计', '每 100 g 先验 × 份量 → kcal 区间'),
]
for i, (h, b) in enumerate(steps):
    y = 1.55 + i * 1.38
    c = rect(s, 0.55, y, 3.55, 1.20, fill=LIGHT2, line_color=LINE)
    card(c, [[(h, 14, True, PRIMARY)], [(b, 11.5, False, DARK)]])
c = rect(s, 0.55, 5.80, 3.55, 0.78, fill=LIGHT, line_color=LINE)
card(c, [[('本地部署', 12.5, True, PRIMARY)], [('FastAPI + 单页应用，模型推理均在本地完成', 10.5, False, DARK)]])
flow = [('图片输入', '224×224'), ('ResNet18', '512 维特征'), ('分类 / 多标签头', 'softmax / sigmoid'), ('门控判断', '通过 / 拒识'), ('网页输出', 'Top-3 + 热量')]
bw = 1.50; gap = 0.18; base_x = 4.35; fy = 1.25; fh = 1.05
for i, (h, b) in enumerate(flow):
    x = base_x + i * (bw + gap)
    c = rect(s, x, fy, bw, fh, fill=PRIMARY if i in (1, 3) else LIGHT, line_color=LINE)
    col = WHITE if i in (1, 3) else PRIMARY
    card(c, [[(h, 11.5, True, col)], [(b, 9.5, False, WHITE if i in (1, 3) else GRAY)]])
    if i < 4:
        rect(s, x + bw + 0.015, fy + 0.37, 0.14, 0.30, fill=ACCENT, shape=MSO_SHAPE.RIGHT_ARROW)
tx(s, 4.35, 2.52, 8.2, 0.3, [('五个功能入口及对应模型', 13, True, PRIMARY)])
rows = [
    ['功能入口', '模型与数据', '输出'],
    ['单菜识别', 'ResNet18 ×5 集成；Food-101 20 类', 'Top-3 + 热量'],
    ['食堂家常菜', 'CNFOOD-241 预训练；20 菜 + 米饭（+其他类）', 'Top-3 / 拒识'],
    ['混合餐盘', '41 类多标签（20 西餐 + 20 食堂 + 米饭）', '多菜 + 整盘热量'],
    ['分格托盘', '2×2 切格；逐格送食堂模型', '每格菜名 + 热量'],
    ['全部菜系', '116 类宽头（Food-101 101 + 15 中餐）', '开放域备用入口'],
]
table(s, 4.35, 2.86, 8.25, rows, [1.45, 4.55, 2.25], row_h=0.50, font_size=10, header_size=10.5, align_center_cols=(0,))
c = rect(s, 4.35, 5.87, 8.25, 0.78, fill=LIGHT, line_color=LINE)
card(c, [[('训练数据', 11, True, PRIMARY), ('：Food-101 20 类（12,000 / 2,000 / 5,000） · Food-101N 6.9 万 · CNFOOD-241 预训练 · 合成混合盘 2.9 万', 10, False, DARK)], [('独立测试集', 11, True, PRIMARY), ('：623 张外部网图 · 392 张中餐实拍 · 100 张真实照（不参与训练）', 10, False, DARK)]], pad=0.10)
notes(s, '【约 45 秒】本工作围绕三个核心问题展开：菜品类别、判定可信度与热量估计。所有功能入口共享 ResNet18 骨干网络，并按照输入类型分发至单菜、食堂、混合餐盘、分格托盘与 116 类宽头五个模式。训练数据包括 Food-101、Food-101N 与 CNFOOD-241；混合餐盘由单菜图像合成约 2.9 万张训练样本；外部网图、中餐实拍与真实食堂图像仅用于独立测试。')

# ================= S3 algorithm principle =================

s = new(); band(s, 'HOW IT WORKS', '02 · 算法原理：分类、开放集判定与热量估计', 3)
col_x = [0.55, 4.57, 8.59]; col_w = 3.95
titles = ['① 分类：ResNet18 特征提取', '② 拒识：开放集判定', '③ 热量：先验与区间估计']
for cx, title in zip(col_x, titles):
    rect(s, cx, 1.15, col_w, 0.55, fill=PRIMARY)
    tx(s, cx + 0.15, 1.15, col_w - 0.25, 0.55, [(title, 14.5, True, WHITE)], anchor=MSO_ANCHOR.MIDDLE, space_after=0)
    rect(s, cx, 1.70, col_w, 5.10, fill=LIGHT2, line_color=LINE)
cx = col_x[0]
c = rect(s, cx + 0.15, 1.88, col_w - 0.30, 1.35, fill=WHITE, line_color=LINE)
card(c, [[('图片 224×224', 11.5, True, PRIMARY)], [('↓ 卷积 + 残差块  y = F(x) + x', 11, False, DARK)], [('↓ 512 维池化特征 → 分类头', 11, False, DARK)]], pad=0.12)
bullets1 = [
    ('单标签（softmax）', '单菜 20 类 / 食堂 21 类 / 宽头 116 类'),
    ('多标签（sigmoid）', '混合盘 41 类，每类独立判断'),
    ('推理增强', '六视图 + 5 模型集成 + 温度校准'),
    ('输出形式', 'Top-3 类别、后验概率与热量区间'),
]
yy = 3.42
for h, b in bullets1:
    tx(s, cx + 0.18, yy, col_w - 0.36, 0.72, [[('• ', 12, True, ACCENT), (h, 11.5, True, PRIMARY), ('：', 11.5, True, DARK), (b, 11, False, DARK)]], space_after=0, line_gap=1.10)
    yy += 0.78
cx = col_x[1]
gate = [
    ('食物 / 包装门控', '基于 512 维池化特征进行二分类，过滤非食物与包装图像'),
    ('中餐域探针', '以线性探针估计输入是否属于食堂菜分布（AUC 0.983）'),
    ('“其他中餐”兜底类', '作为清单外样本的显式类别，避免误归入正常菜品'),
    ('阈值与多视角一致性', '结合置信度阈值与多视角预测一致性，对低置信样本予以拒识'),
]
yy = 1.90
for i, (h, b) in enumerate(gate):
    c = rect(s, cx + 0.15, yy, col_w - 0.30, 1.00, fill=WHITE, line_color=LINE)
    card(c, [[('0%d ' % (i+1) + h, 12, True, PRIMARY)], [(b, 10.5, False, DARK)]], pad=0.10)
    yy += 1.10
c = rect(s, cx + 0.15, 6.15, col_w - 0.30, 0.52, fill=WARM, line_color=ACCENT)
card(c, [[('结果：Top-3 或拒识，并提示切换入口', 10.5, True, ACCENT)]], pad=0.08)
cx = col_x[2]
c = rect(s, cx + 0.15, 1.88, col_w - 0.30, 1.55, fill=WHITE, line_color=LINE)
card(c, [[('点估计 = 每 100 g 热量 × 份量 / 100', 12, True, PRIMARY)], [('区间 = 点估计 × (1 ± s)', 12, True, PRIMARY)], [('s = 15%，置信 < 0.55 时放宽到 25%', 11, False, DARK)]], pad=0.12)
bullets3 = [
    ('份量', '小份 / 常规 / 大份，或直接填克数'),
    ('混合盘 / 托盘', '各部分区间分别计算后再相加'),
    ('输出方式', '始终给区间，不给单一点值'),
    ('示例', '酸辣土豆丝 120×150/100=180 → 150–210 kcal'),
]
yy = 3.55
for h, b in bullets3:
    tx(s, cx + 0.18, yy, col_w - 0.36, 0.60, [[('• ', 12, True, ACCENT), (h, 11.5, True, PRIMARY), ('：', 11.5, True, DARK), (b, 10.8, False, DARK)]], space_after=0, line_gap=1.06)
    yy += 0.64
c = rect(s, cx + 0.15, 6.13, col_w - 0.30, 0.54, fill=LIGHT, line_color=LINE)
card(c, [[('先验来自食物成分表与常见份量，并非对图像的测量', 10, False, DARK)]], pad=0.08)
notes(s, '【约 55 秒】算法分为三个模块。分类模块采用 ResNet18 提取 512 维特征，其中单菜、食堂与 116 类任务使用 softmax 分类头，混合餐盘使用 41 个独立 sigmoid 输出；推理阶段结合六视图测试增强、五模型集成与温度校准。开放集判定模块由食物/包装门控、中餐域探针、“其他中餐”兜底类、置信度阈值及多视角一致性组成，对低置信或分布外样本予以拒识。热量模块根据每 100 g 热量先验与估计份量计算点估计，并输出 ±15% 区间；低置信时放宽至 ±25%。')

# ================= S4 what was done =================

s = new(); band(s, 'IMPLEMENTATION', '03 · 关键改进与工程实现', 4)
cards4 = [
    ('01  两阶段迁移训练', 'Food-101 20 类 → CNFOOD-241 241 类预训练 → 食堂 21 类微调。', '食堂 Top-1：75.4% → 79.8%（+4.4 pt）'),
    ('02  推理增强与概率校准', 'Food-101N 噪声微调；5 模型集成 + 六视图 + 温度校准。', '单菜测试：90.5% → 94.4%'),
    ('03  开放集拒识机制', '食物/包装门控、中餐域探针、“其他中餐”兜底类。', '清单外或低置信样本 → 拒识'),
    ('04  混合餐盘多标签识别', '多标签 sigmoid；每类阈值、四格合并与区域复核。', '混合盘 plate-F1 59.8'),
    ('05  分格托盘逐格识别', '2×2 切格并外扩 4%，逐格输入食堂模型。', '整盘热量 = 各格区间之和'),
    ('06  系统实现与热量估计', '先验 × 份量区间估计；FastAPI + 本地网页五个入口。', '169 项自动化测试通过'),
]
for i, (title, body, hl) in enumerate(cards4):
    col = i % 3; row = i // 3
    x = 0.55 + col * 4.13; y = 1.25 + row * 2.55
    c = rect(s, x, y, 3.98, 2.25, fill=LIGHT2, line_color=LINE)
    card(c, [[(title, 16.5, True, PRIMARY)], [(body, 13, False, DARK)], [(hl, 13, True, ACCENT)]], anchor=MSO_ANCHOR.TOP, pad=0.16)
c = rect(s, 0.55, 6.30, 12.23, 0.40, fill=LIGHT, line_color=LINE)
card(c, [[('流程：数据构建 → 模型训练/微调 → 推理增强 → 开放集判定与后处理 → 本地部署', 11, False, DARK)]], pad=0.08)
notes(s, '【约 45 秒】主要工作包括六方面：采用两阶段迁移训练，使食堂 21 类 Top-1 从 75.4% 提升至 79.8%；结合噪声数据微调、五模型集成、六视图与温度校准，将单菜测试准确率从 90.5% 提升至 94.4%；引入食物/包装门控、中餐域探针与“其他中餐”兜底类实现开放集拒识；针对混合餐盘采用 41 类多标签模型并结合四格合并与区域复核；分格托盘按 2×2 逐格识别；最后将热量区间估计与五个功能入口集成至本地网页，并通过 169 项自动化测试。')

# ================= S5 comparison =================

s = new(); band(s, 'COMPARISON', '04 · 对比实验', 5)
metrics = [
    ('单菜 20 类测试准确率', '90.5% → 94.4%', '单模型单视图 → 5 模型集成 + 六视图 + 温度校准'),
    ('食堂 21 类 Top-1', '75.4% → 79.8%', '无中文预训练 → CNFOOD-241 预训练'),
    ('混合盘 plate-F1', '54.5% → 59.8%', '旧 40 类头 → 新 41 类头'),
    ('3–4 样托盘 F1', '39.1% → 58.8%', '旧 40 类模型 → 新 41 类模型 + 逐格布局'),
]
for i, (lab, big, sub) in enumerate(metrics):
    x = 0.55 + i * 3.11
    c = rect(s, x, 1.18, 2.95, 1.90, fill=WHITE, line_color=LINE)
    card(c, [[(lab, 11, True, GRAY)], [(big, 19, True, GREEN)], [(sub, 10.5, False, DARK)]], pad=0.12)
tx(s, 0.55, 3.30, 7.5, 0.32, [('补充对比结果（同一评测集上的基线 → 改进）', 14, True, PRIMARY)])
rows = [
    ['对比项目', '基线', '改进后'],
    ['混合盘整盘完全正确率（40 类→41 类）', '10.9%', '17.3%'],
    ['托盘整盘完全正确率（无合并→四格合并）', '6.5%', '15.0%'],
    ['外部网图 623 张 Top-1（独立测试）', '—', '95.7%（接受率 84.4%）'],
    ['中餐实拍 392 张 Top-1（独立测试）', '—', '88.5%'],
]
table(s, 0.55, 3.64, 7.55, rows, [4.25, 1.15, 2.15], row_h=0.46, font_size=10.5, header_size=10.5, align_center_cols=(1, 2))
c = rect(s, 8.38, 3.30, 4.42, 2.85, fill=LIGHT2, line_color=LINE)
card(c, [[('模型复杂度与拒识代价', 14, True, PRIMARY)], [('• ResNet18：11.19 M 参数 / 1.82 G MACs（224×224 输入）', 11, False, DARK)], [('• 单帧推理：GPU 约 3.7 ms，CPU 约 17 ms', 11, False, DARK)], [('• 开放集门控（无门控 → 有门控）：域内覆盖 −1.2 pt；未见中餐接受率 23.3→16.1%，非食物 15.1→5.2%', 10.5, False, DARK)], [('• 真实混合盘与托盘性能仍有限，系统定位为辅助估计', 10.5, True, ACCENT)]], anchor=MSO_ANCHOR.TOP, pad=0.14)
tx(s, 0.55, 6.36, 12.25, 0.60, [
    ('对比设置：单菜=单模型单视图 vs 5 模型集成+六视图；食堂=无中文预训练 vs CNFOOD-241 预训练；混合盘/托盘=旧 40 类模型 vs 新 41 类模型；整盘=40→41 类 / 无合并→四格合并。', 8.8, False, GRAY), 
    ('注：混合盘整盘指标基于 1,200 验证盘，托盘整盘指标基于 200 张验证盘；阈值与评估同批选取，结果偏上界；外部网图与中餐实拍为独立测试，无基线对照。', 8.8, False, GRAY),
], space_after=1)
notes(s, '【约 45 秒】本页所有对比均为同一评测集上的项目内部基线 vs 改进方案：单菜是单模型单视图对五模型集成+六视图+温度校准（90.5%→94.4%）；食堂是无中文预训练对 CNFOOD-241 预训练（75.4%→79.8%）；混合盘与托盘是旧 40 类模型对新 41 类模型（54.5%→59.8%；39.1%→58.8%）；额外两组是 40 类→41 类整盘正确率（10.9%→17.3%）与无四格合并→四格合并（6.5%→15.0%）。右侧复杂度与拒识对比为无门控→有门控：域内覆盖仅下降 1.2 pt，域外接受率显著下降。外部网图与中餐实拍只有最终系统结果，没有基线。')

# ================= S6 confusion matrix =================

s = new(); band(s, 'ERROR ANALYSIS', '05 · 混淆矩阵与误差分析', 6)
tx(s, 0.55, 1.10, 6.3, 0.35, [('食堂 21 类测试集混淆矩阵', 15, True, PRIMARY)])
for i, (num, lab) in enumerate([('3,858', '测试样本数'), ('81.5%', 'Top-1'), ('98.1%', 'Top-5')]):
    x = 0.55 + i * 2.18
    c = rect(s, x, 1.55, 2.02, 0.95, fill=LIGHT2, line_color=LINE)
    card(c, [[(num, 16, True, PRIMARY)], [(lab, 10.5, True, GRAY)]], pad=0.08)
tx(s, 0.55, 2.70, 6.3, 0.32, [('矩阵解读与误差来源', 13.5, True, PRIMARY)])
obs = [
    ('主对角线', '行表示真实类别，列表示预测类别；对角线颜色越深，召回率越高。'),
    ('主类识别', '土豆丝 98%、地三鲜 97%、红烧肉 89%，均位于主对角线。'),
    ('误差模式', '相近肉菜间混淆显著（农家小炒肉 76%、红烧鸡 82%、辣子鸡 87%）；other 类召回约 68%，是主要误差来源。'),
]
yy = 3.10
for h, b in obs:
    c = rect(s, 0.55, yy, 6.30, 1.05, fill=(WARM if h == '误差模式' else WHITE), line_color=(RGBColor(0xE8,0xC9,0x9B) if h == '误差模式' else LINE))
    card(c, [[(h, 12.5, True, ACCENT if h == '误差模式' else PRIMARY)], [(b, 10.8, False, DARK)]], pad=0.12)
    yy += 1.16
tx(s, 0.55, 6.60, 6.3, 0.32, [('来源：六视图融合，食堂 21 类官方测试集（20 道菜 + “其他中餐”）。', 9.2, False, GRAY)], space_after=0)
picture(s, 'cn21_confusion.png', 7.30, 1.15, 5.35)
tx(s, 7.30, 6.35, 5.35, 0.55, [('行归一化混淆矩阵；对角线元素为各类召回率。', 9.5, False, GRAY)], space_after=0)
notes(s, '【约 40 秒】该混淆矩阵基于食堂 21 类官方测试集。主对角线元素表示各类召回率：土豆丝、地三鲜、红烧肉等主要类别集中于主对角线。误分主要出现在相近肉菜之间，例如农家小炒肉、红烧鸡与辣子鸡；最下方 other 类召回率约为 68%，是主要误差来源。因此后续改进重点在于清单外样本与相似菜品的区分。')

# ================= S7 examples =================

s = new(); band(s, 'EXAMPLES', '06 · 网页端运行实例', 7)
shots = [
    ('05_canteen_top3.png', '食堂 21 类：Top-3 与热量区间', '酸辣土豆丝 99.0%，150–210 kcal；低概率候选标注“仅供参考”。'),
    ('02_mixed_fries_wings.png', '混合餐盘：多标签识别', '薯条 99.3%、鸡翅 73.7%；整盘 630–840 kcal。'),
    ('03_tray_4cells.png', '分格托盘：逐格识别', '米饭 94.8% / 农家小炒肉 79.3% / 西红柿鸡蛋 76.8% / 包子 53.9%；整盘 920–1330 kcal。'),
]
for i, (fn, cap, desc) in enumerate(shots):
    x = 0.55 + i * 4.16
    p = picture(s, fn, x + 0.06, 1.15, 3.82)
    tx(s, x, 4.65, 3.95, 0.38, [(cap, 13, True, PRIMARY)], space_after=0)
    tx(s, x, 5.02, 3.95, 0.72, [(desc, 10.5, False, DARK)], space_after=0, line_gap=1.08)
c = rect(s, 0.55, 5.92, 12.23, 0.86, fill=LIGHT, line_color=LINE)
card(c, [[('开放集拒识示例', 11.5, True, ACCENT), ('：清单外麻婆豆腐在食堂模式下被拒识（域概率约 85% < 90% 阈值）。', 10.5, False, DARK)], [('说明', 11.5, True, PRIMARY), ('：截图为本地部署的实际运行结果；混合盘与托盘仍存在漏检/误检（plate-F1 59.8）。', 10.5, False, DARK)]], pad=0.10)
notes(s, '【约 30 秒】以上为网页端实际运行示例：食堂模式下输出 Top-3 与热量区间；混合餐盘识别出薯条与鸡翅，并给出整盘热量估计；分格托盘对四个格位逐格识别并累加各格区间。对于清单外的麻婆豆腐，食堂模式予以拒识，避免输出错误类别。')

# ================= S7 summary =================

s = new(); band(s, 'SUMMARY', '07 · 总结与展望', 8)
tx(s, 0.55, 1.15, 6.3, 0.35, [('主要工作与结果', 15, True, PRIMARY)])
done = [
    ('系统闭环', '构建了数据处理、模型训练、开放集拒识与网页部署的完整流程'),
    ('性能提升', '食堂 Top-1 +4.4 pt；单菜集成 94.4%；混合盘 plate-F1 59.8'),
    ('可信输出', '对清单外样本予以拒识；热量以区间形式给出'),
]
for i, (h, b) in enumerate(done):
    y = 1.62 + i * 1.42
    c = rect(s, 0.55, y, 6.25, 1.22, fill=LIGHT2, line_color=LINE)
    card(c, [[(h, 13.5, True, PRIMARY)], [(b, 11.5, False, DARK)]])
tx(s, 7.25, 1.15, 5.5, 0.35, [('局限与展望', 15, True, ACCENT)])
todo = [
    ('真实场景性能受限', '受遮挡与类间差异影响，真实混合盘与合成验证集存在分布差距。'),
    ('兜底类召回不足', '“其他中餐”类召回率约 68%，仍是主要误差来源。'),
    ('份量估计依赖先验', '后续将探索视觉份量估计与更强的开放集分类头。'),
]
for i, (h, b) in enumerate(todo):
    y = 1.62 + i * 1.42
    c = rect(s, 7.25, y, 5.55, 1.22, fill=WARM, line_color=RGBColor(0xE8,0xC9,0x9B))
    card(c, [[(h, 13.5, True, ACCENT)], [(b, 11.5, False, DARK)]])
c = rect(s, 0.55, 6.02, 12.25, 0.72, fill=LIGHT, line_color=LINE)
card(c, [[('可复现性', 11.5, True, PRIMARY), ('：169 项自动化测试 · 9 页 IEEE 英文论文 · 代码 / 数据清单 / 文档均已整理入包', 10.5, False, DARK)]], pad=0.10)
tx(s, 0.55, 6.84, 12.2, 0.32, [('敬请各位老师批评指正！', 13, True, PRIMARY)], align=PP_ALIGN.CENTER, space_after=0)
notes(s, '【约 25 秒】综上，本工作完成了从数据处理、模型训练、开放集拒识到网页部署的完整流程；单菜与食堂识别性能较为稳定，混合餐盘、真实托盘与清单外样本仍存在性能差距，是后续改进方向。汇报完毕，敬请各位老师批评指正。')

prs.save(OUT)
print('saved', OUT, os.path.getsize(OUT), 'bytes', len(prs.slides._sldIdLst), 'slides')

def cjk_w(t):
    return sum(1.0 if ord(ch) > 0x2E80 else 0.56 for ch in t)
def est_lines(t, size_pt, box_in):
    per = size_pt / 72.0
    return max(1, math.ceil(cjk_w(t) * per / max(box_in - 0.2, 0.1)))
issues = []
for i, sl in enumerate(prs.slides, 1):
    for sh in sl.shapes:
        if not sh.has_text_frame: continue
        tf = sh.text_frame; w_in = sh.width / 914400.0; h_in = sh.height / 914400.0
        total = 0.0; txts = []
        for p in tf.paragraphs:
            t = ''.join(r.text for r in p.runs)
            if not t: continue
            size = max((r.font.size.pt if r.font.size else 14) for r in p.runs) if p.runs else 14
            total += est_lines(t, size, w_in - 0.24) * size * 1.18 / 72.0 + 0.04
            txts.append(t[:20])
        if total > h_in + 0.02 and txts:
            issues.append('S%d box %.2fx%.2f need %.2f: %s' % (i, w_in, h_in, total, txts[0]))
print('overflow warnings:', len(issues))
for it in issues: print(' ', it)