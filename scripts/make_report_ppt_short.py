# -*- coding: utf-8 -*-
"""Build a concise 4-slide project report deck (docs/项目汇报PPT.pptx, 16:9).

Structure: cover -> core mechanism -> results + confusion matrix -> web examples.
Speaker notes carry a five-minute plan including the live demo.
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
    tx(slide, 10.6, 7.18, 2.2, 0.28, [('项目汇报 · %d/4' % page, 9, False, GRAY)], align=PP_ALIGN.RIGHT, space_after=0, line_gap=1.0)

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
    ('5 个入口', '单菜 / 食堂 / 混合盘 / 托盘 / 116 类', '统一服务入口'),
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
notes(s, '【约 20 秒】各位老师好，我是李昕泽。本课题围绕校园食堂菜品识别与热量区间估计展开：输入单张菜品图像，系统输出菜名、Top-3 候选及热量区间，并对不在菜单内的样本进行拒识。下面按核心运行机制、核心结果与网页运行实例三部分进行汇报，之后进行实机演示。')

# ================= S2 core mechanism =================

s = new(); band(s, 'CORE MECHANISM', '01 · 核心运行机制', 2)
c = rect(s, 0.55, 1.06, 12.25, 0.82, fill=LIGHT, line_color=LINE)
card(c, [[('离线训练与校准（权重已随包提供）', 11.5, True, PRIMARY)], [('Food-101 20 类受控训练 → CNFOOD-241 241 类预训练 → 食堂 21 类微调；单菜：5 模型集成+六视图+温度校准；混合盘：单菜合成 2.9 万张拼盘训练 41 类多标签头。', 10.2, False, DARK)]], anchor=MSO_ANCHOR.MIDDLE, pad=0.10)
cols = [
    (0.55, 2.05, '① 输入与骨干', [
        ('输入', '224×224 菜品照片；测试时六视图 TTA（翻转 + 裁剪）'),
        ('骨干', 'ImageNet 预训练 ResNet18；尾部微调，输出 512 维池化特征'),
        ('规模', '11.19 M 参数 · 1.82 G MACs（224×224）；5 模型集成'),
        ('校准', '温度缩放 T=0.63（单菜）；食堂头单独温度校准'),
    ]),
    (2.97, 3.30, '② 场景分支（5 个入口）', [
        ('单菜', 'Food-101 20 类 softmax；5 模型集成 + 六视图；温度 T=0.63'),
        ('食堂', 'CNFOOD-241 预训练；部署头 22 路（20 菜 + 米饭 + 其他中餐）；官方 21 类测试 Top-1 79.8%'),
        ('混合盘', '41 类多标签 sigmoid（20 西餐 + 20 食堂 + 米饭）；逐类阈值 0.15–0.82，最多 4 样 + 区域复核'),
        ('分格托盘', '2×2 切格并外扩 4%，逐格送入食堂头（翻转 TTA）；各格区间相加'),
        ('全部菜系', '116 类宽头（Food-101 101 类 + 15 中餐），作为宽口径兜底'),
    ]),
    (6.64, 2.68, '③ 门控与拒识', [
        ('食物/包装门控', '512 维特征线性二分类：过滤非食物、空盘或包装图像'),
        ('中餐域探针', '线性探针判断是否属于食堂菜分布（AUC 0.983）；域外样本拒识'),
        ('“其他中餐”兜底', '清单外中餐进入显式兜底类，不占正常菜类'),
        ('阈值 + 一致性', '后验阈值、多视角一致性及门控共同判定；不确定即拒识'),
        ('拒识输出', '保留最接近候选与拒识原因，并提示切换入口或重拍'),
    ]),
    (9.69, 3.09, '④ 输出与热量区间', [
        ('Top-3 候选', '菜名 + 后验概率 + 热量区间；被接受结果列满三条，概率 < 10% 标“仅作参考”'),
        ('热量公式', 'kcal = 每 100 g 热量先验 × 份量 / 100；份量可选小/常规/大份或填克数'),
        ('区间', '默认 ±15%；置信度 < 0.55 时放宽至 ±25%；始终输出区间'),
        ('多部分合计', '混合盘/托盘各菜或各格区间分别计算后相加（餐盘合计）'),
    ]),
]
for x, w, title, items in cols:
    hdr = rect(s, x, 2.06, w, 0.44, fill=PRIMARY)
    card(hdr, [[(title, 11.8, True, WHITE)]], pad=0.06)
    body = rect(s, x, 2.50, w, 3.32, fill=LIGHT2, line_color=LINE)
    body_lines = []
    for lead, detail in items:
        body_lines.append([('• ' + lead + '：', 10.9, True, PRIMARY), (detail, 10.5, False, DARK)])
    card(body, body_lines, anchor=MSO_ANCHOR.MIDDLE, pad=0.09)
for x in (2.65, 6.32, 9.37):
    rect(s, x, 3.62, 0.28, 0.36, fill=ACCENT, shape=MSO_SHAPE.RIGHT_ARROW)
c = rect(s, 0.55, 6.02, 12.25, 0.80, fill=LIGHT, line_color=LINE)
card(c, [[('在线服务：', 11.2, True, PRIMARY), ('FastAPI + 本地网页（单页 5 个入口）；拖图即识别；单菜与食堂显示 Top-3 卡片，混合盘显示多个部分，托盘显示 2×2 逐格；拒识时给出原因并提示可切换入口。', 10.3, False, DARK)]], anchor=MSO_ANCHOR.MIDDLE, pad=0.10)
notes(s, '【约 65 秒】核心运行机制分为离线训练与在线推理两层。离线阶段先在 Food-101 20 类做受控训练，再用 CNFOOD-241 的 241 类做中文菜预训练，最后在食堂 21 类上微调；单菜入口采用 5 个模型集成、六视图测试增强与温度校准 T=0.63；混合盘由单菜合成 2.9 万张拼盘，训练 41 类多标签头，并按验证集给每类校准阈值。在线阶段输入 224×224 菜品照片，ImageNet 预训练 ResNet18 尾部微调后输出 512 维特征：五个入口分别走向单菜 20 类、食堂 22 路（20 道菜 + 米饭 + 其他中餐）、混合盘 41 类、分格托盘 2×2 和 116 类宽头。门控层用食物/包装二分类、中餐域探针、其他中餐兜底类以及阈值和多视角一致性共同判定是否拒识；被接受的结果输出 Top-3 菜名、后验概率与热量区间，热量按每 100 克先验乘份量计算，默认 ±15%，低置信时放宽至 ±25%，混合盘或托盘则把各菜/各格区间相加。')

# ================= S3 results =================

s = new(); band(s, 'RESULTS', '02 · 核心结果', 3)
metrics = [
    ('单菜 20 类测试准确率', '90.5% → 94.4%', '单模型单视图 → 5 模型集成 + 六视图'),
    ('食堂 21 类 Top-1', '75.4% → 79.8%', '无中文预训练 → CNFOOD-241 预训练'),
    ('混合盘 plate-F1', '54.5% → 59.8%', '旧 40 类头 → 新 41 类头'),
    ('3–4 样托盘 F1', '39.1% → 58.8%', '旧 40 类模型 → 新 41 类模型 + 逐格布局'),
]
for i, (lab, big, sub) in enumerate(metrics):
    x = 0.55 + i * 3.10
    c = rect(s, x, 1.08, 2.93, 1.62, fill=WHITE, line_color=LINE)
    card(c, [[(lab, 10.5, True, GRAY)], [(big, 18, True, GREEN)], [(sub, 9.6, False, DARK)]], pad=0.10)
tx(s, 0.55, 2.97, 6.0, 0.32, [('补充结果（同一评测集）', 13.5, True, PRIMARY)])
rows = [
    ['对比项目', '基线', '改进后'],
    ['混合盘整盘正确率（40→41 类）', '10.9%', '17.3%'],
    ['托盘整盘正确率（无→四格合并）', '6.5%', '15.0%'],
    ['外部网图 623 张 Top-1（独立）', '—', '95.7%（接受 84.4%）'],
    ['中餐实拍 392 张 Top-1（独立）', '—', '88.5%'],
]
table(s, 0.55, 3.34, 6.25, rows, [2.85, 1.30, 2.10], row_h=0.44, font_size=9.8, header_size=10.0, align_center_cols=(1, 2))
tx(s, 0.55, 5.62, 6.25, 0.60, [('注：主对比与整盘对比均为项目内部基线 vs 改进；验证盘阈值与评估同批选取，结果偏上界；外部测试不设基线。', 8.8, False, GRAY)])
tx(s, 7.10, 2.95, 5.68, 0.32, [('误差分析：食堂 21 类混淆矩阵（test 3,858）', 12.5, True, PRIMARY)])
bullets3 = [
    '食堂 21 类（n=3,858）：Top-1 81.5%，Top-5 98.1%。',
    '主要类别稳定：土豆丝 98%、地三鲜 97%、红烧肉 89%。',
    '主要误差：相近肉菜互混（农家小炒肉 76%、烧鸡 82%、辣子鸡 87%）。',
    '“其他中餐”桶召回约 68%，是最大误差来源。',
]
tx(s, 7.10, 3.36, 2.22, 2.85, [(t, 9.2, False, DARK) for t in bullets3], space_after=5, line_gap=1.08)
picture(s, 'cn21_confusion.png', 9.48, 3.28, 3.20)
tx(s, 9.48, 6.22, 3.20, 0.26, [('行为真实菜，列为预测菜；颜色越深召回越高', 8.2, False, GRAY)])
tx(s, 0.55, 6.52, 12.25, 0.35, [('复杂度：ResNet18 11.19 M 参数 / 1.82 G MACs（224×224）；单帧推理 GPU 约 3.7 ms、CPU 约 17 ms。开放集门控代价：域内覆盖 −1.2 pt；未见中餐接受率 23.3%→16.1%，非食物 15.1%→5.2%。', 8.8, False, GRAY)], space_after=0)
notes(s, '【约 60 秒】结果分两部分。四组主对比均为同一评测集上的项目内部基线 vs 改进：单菜 20 类由单模型单视图的 90.5% 提升到 5 模型集成与六视图的 94.4%；食堂 21 类由无中文预训练 75.4% 提升到 CNFOOD-241 预训练 79.8%；混合盘 plate-F1 由旧 40 类头 54.5% 提升到新 41 类头 59.8%；3–4 样托盘 F1 由 39.1% 提升到 58.8%；加入四格合并后托盘整盘正确率由 6.5% 提升到 15.0%。右侧混淆矩阵看三件事：主要类别在对角线上（土豆丝 98%、地三鲜 97%）；错误集中在相近肉菜互混；其他中餐桶召回约 68%，是最大误差来源。底部是复杂度与拒识代价，完整结果与失败案例都保存在结果表和论文中。')

# ================= S7 examples =================

s = new(); band(s, 'EXAMPLES', '03 · 网页端运行实例', 4)
shots = [
    ('05_canteen_top3.png', '食堂 21 类：Top-3 与热量区间', '酸辣土豆丝 99.0%，150–210 kcal；低概率候选标注“仅作参考”。'),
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
notes(s, '【约 35 秒，随后切到实机演示】以上为网页端实际运行示例：食堂模式下输出 Top-3 与热量区间，低概率候选标注为“仅作参考”；混合餐盘识别薯条与鸡翅并给出整盘热量估计；分格托盘对四个格位逐格识别并累加各格区间。对于清单外的麻婆豆腐，食堂模式予以拒识，避免输出错误类别。截图来自本地部署的实际运行结果；下面切换至实机进行演示。')


prs.save(OUT)
print('saved', OUT, os.path.getsize(OUT), 'bytes', len(prs.slides), 'slides')
