# -*- coding: utf-8 -*-
"""Build a concise 4-slide project report deck (docs/项目汇报PPT.pptx, 16:9).

Structure: cover -> core mechanism -> results + confusion matrix -> reproducibility.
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
tx(s, 0.9, 1.0, 11.6, 0.9, [('校园食堂菜品识别与热量区间估算', 38, True, PRIMARY)])
tx(s, 0.92, 1.98, 11.6, 0.5, [('核心运行机制 · 核心结果 · 可复现性', 20, False, GRAY)])
tx(s, 0.92, 2.62, 11.6, 0.45, [('输入一张菜品照片：Top-3 菜名与热量区间；不确定时拒识。', 14, False, RGBColor(0x8A,0x93,0x9E))])
rect(s, 0.92, 3.25, 1.6, 0.045, fill=ACCENT, shape=MSO_SHAPE.RECTANGLE)
stats = [
    ('5 个入口', '单菜 / 食堂 / 混合盘 / 托盘 / 116 类', '同一骨干，按场景切换分类或检测头'),
    ('169 项', '自动化测试全部通过', '核心指标可由脚本重算'),
    ('1 键启动', '双击 启动网页演示.cmd', '本地运行，约 60 秒打开网页'),
]
for i, (big, lab, sub) in enumerate(stats):
    x = 0.92 + i * 3.95
    c = rect(s, x, 3.70, 3.78, 1.72, fill=LIGHT, line_color=LINE)
    card(c, [[(big, 22, True, PRIMARY)], [(lab, 12.5, True, DARK)], [(sub, 10.5, False, GRAY)]])
tx(s, 0.92, 5.95, 11.6, 0.4, [('汇报人：李昕泽 · 202400390048', 14, True, DARK)])
tx(s, 0.92, 6.44, 11.6, 0.4, [('山东大学人工智能学院 · 人工智能专业　|　神经网络与深度学习课程大作业　|　2026 年 12 月', 12, False, GRAY)])
notes(s, '【约 20 秒】各位老师好，我是李昕泽。本汇报只讲三件事：第一，系统如何从一张照片得到菜名与热量区间；第二，核心结果；第三，如何一键运行和复现。讲完后我会切到网页做约两分钟的实机演示。')

# ================= S2 core mechanism =================

s = new(); band(s, 'CORE MECHANISM', '01 · 核心运行机制', 2)
c = rect(s, 0.55, 1.06, 12.25, 0.82, fill=LIGHT, line_color=LINE)
card(c, [[('离线训练与校准（权重已随包提供）', 11.5, True, PRIMARY)], [('Food-101 20 类受控训练 → CNFOOD-241 241 类预训练 → 食堂 21 类微调；单菜：5 模型集成+六视图+温度校准；混合盘：单菜合成 2.9 万张拼盘训练 41 类多标签头。', 10.2, False, DARK)]], anchor=MSO_ANCHOR.MIDDLE, pad=0.10)
cols = [
    (0.55, 2.05, '① 输入与骨干', [
        ('输入', '224×224 菜品照片；测试时做六视图与翻转增强'),
        ('骨干', 'ResNet18 尾部微调；512 维池化特征'),
        ('规模', '11.19 M 参数 · 1.82 G MACs（224×224）'),
    ]),
    (2.97, 3.30, '② 场景分支（5 个入口）', [
        ('单菜', '20 类 softmax；5 模型集成，温度 T=0.63'),
        ('食堂', '21 类 softmax（20 菜 + “其他中餐”类）'),
        ('混合盘', '41 类多标签 sigmoid；每类阈值'),
        ('分格托盘', '2×2 切格，逐格送入食堂模型'),
        ('全部菜系', '116 类宽头（Food-101 101 类 + 15 中餐）'),
    ]),
    (6.64, 2.68, '③ 门控与拒识', [
        ('食物/包装门控', '512 维特征二分类，过滤非食物或包装图像'),
        ('中餐域探针', '线性探针判断是否属于食堂菜分布（AUC 0.983）'),
        ('“其他中餐”兜底', '清单外样本进入显式兜底类，不占正常菜类'),
        ('阈值 + 一致性', '置信度阈值与多视角一致性共同决定拒识'),
    ]),
    (9.69, 3.09, '④ 输出与热量区间', [
        ('Top-3 候选', '菜名 + 后验概率 + 热量区间'),
        ('热量公式', 'kcal = 每 100 g 热量 × 份量 / 100'),
        ('区间', '默认 ±15%；置信度 < 0.55 时放宽至 ±25%'),
        ('多部分合计', '混合盘/托盘：各菜或各格区间分别计算后相加'),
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
notes(s, '【约 65 秒】核心运行机制分两层。上层是离线训练与校准：在 Food-101 20 类做受控训练，再用 CNFOOD-241 的 241 类做中文菜预训练，最后在食堂 21 类上微调；单菜入口使用 5 个模型集成、六视图测试增强与温度校准；混合盘用单菜合成 2.9 万张拼盘训练 41 类多标签头。下层是在线推理：输入 224×224 图片，ResNet18 提取 512 维特征，按五个入口路由到不同分类或检测头；食物/包装门控、中餐域探针、“其他中餐”兜底类以及阈值与多视角一致性共同决定是否拒识；被接受的结果输出 Top-3 菜名与热量区间，热量按每 100 克先验乘份量计算，默认 ±15%，低置信时放宽到 ±25%，混合盘或托盘则把各部分区间相加。')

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

# ================= S4 reproducibility =================

s = new(); band(s, 'REPRODUCIBILITY', '03 · 可复现性：一键运行与验证', 4)
steps4 = [
    ('① 打开项目', ['E:/项目作业/food_project', '（或课程提交包中的 02_code）']),
    ('② 一键启动', ['双击 启动网页演示.cmd', '约 60 秒后自动打开', 'http://127.0.0.1:8000']),
    ('③ 拖图验证', ['data/external/demo_upload', '（提交包：04_demo/test_images）']),
]
for i, (title, body) in enumerate(steps4):
    x = 0.55 + i * 4.25
    c = rect(s, x, 1.08, 3.72, 1.15, fill=LIGHT, line_color=LINE)
    card(c, [[(title, 12.5, True, PRIMARY)]] + [([('', 9.5, False, DARK)][0:0] + [(t, 9.5, False, DARK)]) for t in body], pad=0.10)
for x in (4.35, 8.60):
    rect(s, x, 1.48, 0.36, 0.34, fill=ACCENT, shape=MSO_SHAPE.RIGHT_ARROW)
c = rect(s, 0.55, 2.45, 6.00, 3.60, fill=LIGHT2, line_color=LINE)
card(c, [[('运行条件（已满足）', 13, True, PRIMARY)],
          [('• ', 10.3, True, PRIMARY), ('权重随包：8 个 best.pt（5 个单菜集成成员 + 41 类混合盘头 + 食堂 22 路头 + 116 类宽头）及门控/校准 JSON。', 10.0, False, DARK)],
          [('• ', 10.3, True, PRIMARY), ('离线本地：FastAPI + 本地网页，无需联网或外网账号；GPU/CPU 均可推理。', 10.0, False, DARK)],
          [('• ', 10.3, True, PRIMARY), ('环境：Python 3.13 + requirements.txt；演示机已配置 .venv，换机按 02_code/README.md 配置。', 10.0, False, DARK)],
          [('• ', 10.3, True, PRIMARY), ('演示素材：data/external/demo_upload 中已准备 11 张测试图。', 10.0, False, DARK)],
          [('• ', 10.3, True, PRIMARY), ('提交包结构：01_paper（论文 PDF）/ 02_code（源码+权重+启动器）/ 03_results（115 张结果表 + 18 张图）/ 04_demo（截图+演示步骤+测试图）。', 10.0, False, DARK)]], anchor=MSO_ANCHOR.TOP, pad=0.15)
c = rect(s, 6.75, 2.45, 6.03, 3.60, fill=LIGHT2, line_color=LINE)
tx(s, 6.95, 2.62, 5.65, 0.34, [('验证结果（可复现性证据）', 13, True, PRIMARY)])
rows = [
    ['检查命令（在项目根目录）', '预期结果'],
    ['pytest tests -q', '169 passed'],
    ['python scripts/check_demo_shots.py', 'all 11 shots match'],
    ['curl.exe -s http://127.0.0.1:8000/api/health', 'ok: true'],
    ['python scripts/make_paper_numbers.py', '重算 paper/numbers.tex'],
]
table(s, 6.95, 3.06, 5.63, rows, [3.35, 2.28], row_h=0.40, font_size=8.8, header_size=9.2)
tx(s, 6.95, 5.22, 5.63, 0.60, [('说明：以上验证在项目 .venv 中实测通过；check_demo_shots 需网页服务运行；测试与重算脚本不依赖 GPU。', 8.8, False, GRAY)])
c = rect(s, 0.55, 6.20, 12.25, 0.66, fill=LIGHT, line_color=LINE)
card(c, [[('复现路径：', 9.8, True, PRIMARY), ('数据准备（02_code README §3）→ 训练/评估（scripts/）→ 论文数字（make_paper_numbers.py）→ 演示（启动网页演示.cmd）。原始数据集不随包（约 50 GB）；权重、评测表格、图表与演示截图随包提供。', 9.2, False, DARK)]], anchor=MSO_ANCHOR.MIDDLE, pad=0.10)
notes(s, '【约 35 秒，然后切到浏览器实机演示】这一页说明如何运行和复现：在项目目录双击启动网页演示.cmd，等约 60 秒会自动打开本地页面；权重与校准文件已经随包，不需要重新训练，也不需要联网。右侧是我实际跑过的验证：169 项测试通过，11 张演示图的数字校验全部匹配，服务健康检查正常，论文数字也能由脚本重算。这三步已经在后台准备好，下面切到浏览器做实机演示。')

prs.save(OUT)
print('saved', OUT, os.path.getsize(OUT), 'bytes', len(prs.slides), 'slides')
