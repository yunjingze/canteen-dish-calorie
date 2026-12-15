# 校园食堂菜品识别与热量区间估算

课程项目作业 02 的完整实现：拍照识别 20 类菜品，输出 **Top-3 菜品 + 粗略热量区间**，并配有可交互的网页界面。

- 数据集：**Food-101**（Bossard et al., ECCV 2014）官方划分的子集，20 类，训练 12,000 / 验证 2,000 / 测试 5,000 张。
- 模型：ResNet-18、MobileNetV3-Small（ImageNet 预训练 + 分类头重训 + 最后一阶段解冻微调）。
- 对比实验：冻结 vs 解冻、公开测试集 vs 食堂代理域、颜色增强前后、ImageNet 预训练 vs 随机初始化。
- 额外分析：置信度校准（温度缩放）、份量切换与手动输入重量对热量区间的影响。
- 混合餐盘：多标签模型判断盘子里同时有哪几样菜（薯条 + 鸡翅，或西红柿炒蛋 + 炒青菜 + 米饭这类食堂托盘），每部分单独选份量或填克数，输出各部分与整盘热量区间。
- 分格托盘：真实塑料托盘按 2×2 切成四格逐格识别，每格一张卡（左上/右上/左下/右下），可选份量或填克数，整盘合计实时相加；虾仁、干煸豆角这类清单外的菜走「清单外兜底」。
- 指标：Accuracy、Macro-F1、混淆矩阵、跨域性能、ECE、Params、MACs、GPU/CPU 推理耗时。

## 1. 目录结构

```
food_project/
├─ data/                     # 数据（不入库，见第 3 节）
│  ├─ raw_hf/               # HuggingFace food101 parquet 原始分片
│  ├─ raw/food-101/         # 抽取后的 images/ 与 images_test/（20 类）
│  ├─ wide/                 # 116 类（Food-101 101 类 + 15 道中餐）：raw/ 与 splits/{train,val,test}
│  ├─ external/             # brand_menu.json（麦当劳中国官网营养表，见 5.6）、cnfood241_*.zip
│  └─ splits/               # train / val / test / canteen / canteen_clean / mixed / mixed_real / tray / cn241_full / cn241_21 / cn241_22 / cn241_all / negatives
├─ src/foodcls/
│  ├─ classes.py            # 20 类定义：英文名、中文名、每 100 g 热量、常见份量
│  ├─ classes_wide.py       # 116 类定义（前 101 个为 Food-101，按字母序对齐旧权重）
│  ├─ classes_cn.py         # 食堂 20 道家常菜定义（CNFOOD-241 子集，中文名、热量、份量）
│  ├─ plate_classes.py      # 混合餐盘 41 类：20 西餐 + 20 食堂 + 米饭（顺序固定，前 40 对齐旧权重）
│  ├─ calorie.py            # 热量区间估算（低置信度放宽、份量缩放、手动重量）
│  ├─ brands.py             # 连锁品牌营养参考（官网菜单 → 类别对照与可搜索面板）
│  ├─ mixed.py              # 混合餐盘：合成多标签样本（分格托盘 / 斜切 / 贴片，20/40/41 类通用）、整帧 + 四格合并、热量合计
│  ├─ tray.py               # 分格托盘：2×2 切格、逐格判读（含清单外兜底）、逐格热量合计
│  ├─ foodgate.py           # 食物/非食物门控：512 维池化特征上的线性头（p ≥ 0.20）
│  ├─ packaging_head.py     # 包装照否决头：整帧 512 维特征上的线性头（p ≥ 0.80）
│  ├─ data.py               # 数据集、变换、食堂拍摄退化流水线
│  ├─ models.py             # 三种网络 + 三种微调策略
│  ├─ train.py              # 训练/评估入口（AMP、AdamW、余弦退火、按 val Macro-F1 存最优）
│  ├─ utils.py              # 指标、ECE、Params、THOP MACs、延迟测量
│  ├─ app.py                # FastAPI 网页服务（含 /api/qr.png、manifest、sw.js）
│  ├─ predict.py            # 命令行单图预测
│  └─ static/               # 前端单页 index.html、PWA manifest、Service Worker、应用图标
├─ miniprogram/             # 微信小程序版（导入微信开发者工具，改 config.js 的 BASE_URL）
├─ docs/                    # 使用文档：永久公网地址.md、微信小程序上手指南.md、HISTORY.md（历轮完整记录归档）
├─ scripts/
│  ├─ fetch_food101_hf.py   # 从 hf-mirror 下载 parquet 分片
│  ├─ extract_food101_hf.py # 抽取 20 类（或 --all 抽全 101 类）到本地目录结构
│  ├─ prepare_data.py       # 生成 train/val/test/canteen 划分
│  ├─ prepare_wide_data.py  # Food-101 101 类的 train/val/test 划分（650/100/250 每类）
│  ├─ fetch_kaggle.py       # 匿名下载 Kaggle 数据集（多线程分段 Range）
│  ├─ add_chinese_dishes.py # 解压 16 道中餐，按自带划分并入 data/wide/splits
│  ├─ fetch_brand_nutrition.py # 抓麦当劳中国官网营养表 → data/external/brand_menu.json
│  ├─ run_all.py            # 一键跑 6 组实验 + benchmark + 画图
│  ├─ train_mixed.py        # 训练多标签混合餐盘模型（--classes plate 时 20 西餐 + 20 食堂，menu 再加米饭）
│  ├─ train_wide.py         # 训练 116 类模型（--init 热启动扩类，三视角 TTA + 温度缩放）
│  ├─ make_mixed_samples.py # 生成网页用的混合餐盘示例图与真值 labels.json（含 cuisine）
│  ├─ eval_mixed_plate.py   # 40 / 41 类餐盘的验证盘评估：阈值扫描、逐类阈值、三到四样托盘、真实照旁证
│  ├─ benchmark.py          # Params / MACs / GPU-CPU 延迟
│  ├─ make_figures.py       # 论文与报告用图
│  ├─ make_paper_numbers.py # 从结果文件生成 LaTeX 数字宏
│  ├─ make_readme.py        # 由结果生成下方表格
│  ├─ fit_temperature.py    # 温度缩放校准（val 上拟合，输出 calibration.json）
│  ├─ eval_real_photos.py   # 用真实食堂照片评估（两种目录布局）
│  ├─ eval_mixed.py         # 混合餐盘阈值细扫（写 mixed_threshold.json / 画阈值曲线）
│  ├─ eval_mixed_plate.py   # 40 / 41 类餐盘评估：西餐盘 / 食堂盘各 600 个 + 200 个三到四样托盘，扫阈值 + 逐类校准
│  ├─ eval_openset.py       # 开集门控：三视角一致性，误报/检出率与分布图
│  ├─ eval_wide_domain.py   # 116 类模型在 20 类食堂数据上的对比评估
│  ├─ eval_wide_gate.py     # 116 类模式的门控阈值（官方 test 最差分数的 5% 分位）
│  ├─ eval_wide_groups.py   # 116 类 test 评测：单视角 / TTA / ECE / 分组 / 每类
│  ├─ eval_wide_candidate.py # 换主干实验：候选 116 类权重放进现役同一套评分
│  ├─ compare_wide_backbones.py # 把几个候选 116 类权重的指标并成一张对照表
│  ├─ pdl.py                # 多线程 HTTP Range 下载器（大文件直链，12 线程约 12 MB/s）
│  ├─ prepare_cn241.py      # 解压 CNFOOD-241 并抽食堂 20 道 → data/splits/cn241_full
│  ├─ train_cn241.py        # 训练 / 线性探针 20 道食堂模型（--mode probe|finetune）
│  ├─ eval_cn_scope.py      # 食堂模型的门控阈值（清单内保留率 vs 清单外挡掉率）
│  ├─ eval_cn_domain.py     # 食堂模型在真实食堂照（西餐）上的越界行为
│  ├─ eval_tta.py           # 测试时增强（翻转/五裁剪/多尺度）与代理域重抽（种子 7）
│  ├─ finalize_wide.py      # 单次遍历 test 重算单视角/TTA/ECE，写回 results.json
│  ├─ make_wide_figure.py   # 画 20 类 vs 116 类在同一评分下的对比图
│  ├─ start_demo.ps1        # 一键启动网页（监听 0.0.0.0，打印局域网地址，-Qr 出扫码图）
│  ├─ start_public.ps1      # 公网临时链接（Cloudflare 快速隧道，任何网络都能打开）
│  ├─ setup_cloudflare_tunnel.ps1 # 固定地址：创建 Cloudflare 命名隧道并绑定自己的域名
│  ├─ start_permanent.ps1    # 固定地址：启动后端 + 命名隧道（配合上一个脚本）
│  ├─ start_funnel.ps1       # 固定地址：Tailscale Funnel（不买域名）
│  ├─ start_ngrok.ps1        # 固定地址：ngrok 免费固定域名（有配额）
│  ├─ package_demo.ps1      # 打包成可发给他人独立运行的 zip
│  ├─ demo_screenshot.ps1   # 启动服务并截图网页
│  └─ make_icons.py         # 生成 PWA 图标（192 / 512 / maskable）
├─ tests/                   # unittest：热量区间规则、类别表/变换/模型工厂契约
├─ results/
│  ├─ runs/<实验名>/        # best.pt, last.pt, history.csv, results.json, pred_*.npz
│  │                        # （含 20 类的 E1–E6、resnet18_multilabel_*、resnet18_food101、
│  │                        #  resnet18_food101_cn116）
│  ├─ figures/              # 混淆矩阵、曲线、Grad-CAM、开集分布、缩放对比、网页截图
│  └─ tables/               # complexity.json、summary.csv、mixed*.json、openset_gate.json、wide_*.json、gate_oof.json / foodgate_linear.json / packaging_linear.json
└─ paper/                   # IEEE 会议格式英文论文（LaTeX）
```

## 2. 环境

- Windows + Python 3.13，NVIDIA RTX 4060 Laptop (8 GB)，PyTorch 2.11.0 + CUDA 12.8。
- 安装：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

预训练权重默认缓存到 `food_project/.torch`（由 `src/foodcls/__init__.py` 设置 `TORCH_HOME`），无需写入用户目录。

单元测试用标准库 `unittest`，不需要 pytest，也不需要数据集（123 个用例，约 3 秒；pytest 收 141 个）：

```powershell
cd "E:\项目作业\food_project"
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

覆盖：热量区间的边界（克数覆盖份量先验、低置信度加宽、取整）、类别表一致性、训练/评测变换的形状、模型工厂与微调冻结策略。

## 3. 数据准备

```powershell
# 1) 下载 Food-101 的 parquet 分片（约 4.7 GB，来自 hf-mirror 镜像）
python scripts/fetch_food101_hf.py --workers 4
# 2) 抽取本实验使用的 20 类
python scripts/extract_food101_hf.py
# 3) 划分：官方 train 750/类 -> train 600 + val 100 + probe 50；官方 test 250/类 -> test
python scripts/prepare_data.py
```

划分原则：

- 训练、验证、测试三部分**互不重叠**，且测试集严格来自 Food-101 官方 test 划分。
- `canteen_clean`（每类 50 张，共 1,000 张）不参与训练和选模，只用于生成 `canteen` 代理域。
- `canteen` 是对 `canteen_clean` 做手机拍摄退化（旋转、透视、裁剪、暖光/荧光白平衡、亮度对比度、高斯/运动模糊、暗角、噪声、JPEG 35–65）得到的**代理域**，用于模拟"食堂实拍"。真实手机照片可直接上传到网页界面，或放进 `data/splits/canteen/<类名>/` 后重跑评估脚本，无需改代码。

另外三套数据不参与课程协议的 20 类划分，只在第 5.5、5.7 节的扩展实验里用：Food-101N 的 20 类清洁标注子集（`data/external/food101n_20cls`，用于 E7 微调）、16 道中餐名菜（`data/external/16chinese.zip` → `data/wide`）与 CNFOOD-241 的 20 道食堂家常菜（`data/external/cnfood241_*.zip` → `data/splits/cn241_full`）。下载命令见第 4 节对应小节，各数据集的许可与归属见根目录 `NOTICE`。

## 4. 训练与评估

```powershell
cd src
# 单组实验（示例：解冻最后阶段 + 颜色增强，12 epochs）
.\.venv\Scripts\python.exe -m foodcls.train --data-root ../data --out ../results/runs/resnet18_last_stage_aug --tag resnet18_last_stage_aug --arch resnet18 --mode last_stage --epochs 12 --color-aug
```

`--mode` 可选 `frozen` / `last_stage` / `full`；`--arch` 可选 `resnet18` / `mobilenet_v3_small` / `efficientnet_b0`。
加 `--no-pretrained` 可从头训练（随机初始化），用于消融"ImageNet 预训练到底贡献多少"：

```powershell
.\.venv\Scripts\python.exe -m foodcls.train --data-root ../data --out ../results/runs/resnet18_scratch_noaug --tag resnet18_scratch_noaug --arch resnet18 --mode full --no-pretrained --epochs 12
```

一键复现全部 6 组实验、复杂度基准与所有图表：

```powershell
.\.venv\Scripts\python.exe scripts/run_all.py
```

训练使用 AdamW（头 1e-3 / 主干 1e-4）、余弦退火、label smoothing 0.1、AMP，按验证集 Macro-F1 选择最优权重，训练结束后一次性评测 val / test / canteen 三个集合。

混合餐盘模型（多标签，二值交叉熵）单独训练，盘面由单菜训练图现场合成（默认 20 道西餐；`--classes plate` 接上食堂 20 道共 40 类；`--classes menu` 再加米饭共 41 类，这是现在部署的那个）：

```powershell
.\.venv\Scripts\python.exe scripts/train_mixed.py --classes menu --epochs 5 --batch-size 32 --n-train 24000 --n-canteen 300 --n-real 80 --workers 3 --init-ckpt results/runs/resnet18_multilabel_plate41_tray/last.pt --out results/runs/resnet18_multilabel_plate41_tray2
.\.venv\Scripts\python.exe scripts/eval_mixed_plate.py --ckpt results/runs/resnet18_multilabel_plate41_tray2/best.pt
.\.venv\Scripts\python.exe scripts/make_mixed_samples.py
```

每个训练盘以 25% / 35% / 28% / 12% 的概率放 1 / 2 / 3 / 4 样菜，盘面布局三选一：**分格托盘**约一半（2×2 / 1×3 / 3×1 / 2×1 / 1×2 的圆角托盘、中间画塑料肋、一格一样菜，允许留空格），**斜切或三扇区**掩膜羽化混合约 22%，**一大块主菜上加 6%–35% 面积的小块椭圆贴片**约 28%；目标为对应类数的多热向量（20 / 40 / 41 维）。阈值在验证盘上扫描取 F1 最优，再按类各校准一遍，同时报告同一权重在单菜测试集上的 Top-1，确保多标签能力没有把单菜识别带崩。41 类结果见 5.3。

116 类扩展模型（Food-101 101 类 + 15 道中餐；从 101 类权重热启动，全量微调）：

```powershell
.\.venv\Scripts\python.exe scripts/fetch_kaggle.py --dataset patzer0/16-famous-chinese-dishes --out data/external/16chinese.zip
.\.venv\Scripts\python.exe scripts/add_chinese_dishes.py
.\.venv\Scripts\python.exe scripts/prepare_wide_data.py
.\.venv\Scripts\python.exe scripts/train_wide.py --epochs 10 --batch-size 96 --workers 6 --out results/runs/resnet18_food101
.\.venv\Scripts\python.exe scripts/train_wide.py --epochs 4 --batch-size 96 --workers 6 --init results/runs/resnet18_food101/best.pt --lr-head 5e-4 --lr-backbone 5e-5 --out results/runs/resnet18_food101_cn116
.\.venv\Scripts\python.exe scripts/eval_wide_groups.py --run results/runs/resnet18_food101_cn116
.\.venv\Scripts\python.exe scripts/eval_wide_domain.py
```

食堂 20 道家常菜（CNFOOD-241 子集，见 5.7）：

```powershell
.\.venv\Scripts\python.exe scripts/prepare_cn241.py --class-xls data/external/cnfood241_class_name.xls --train-zip data/external/cnfood241_train600x600.zip --val-zip data/external/cnfood241_val600x600.zip --out data/splits/cn241_full
.\.venv\Scripts\python.exe scripts/train_cn241.py --mode probe --data-root data/splits/cn241_full --classes results/tables/cn241_classes_full.json
.\.venv\Scripts\python.exe scripts/train_cn241.py --mode finetune --data-root data/splits/cn241_full --classes results/tables/cn241_classes_full.json --init results/runs/resnet18_last_stage_aug_f101n/best.pt --epochs 8 --batch-size 64 --workers 4 --out results/tables/cn241_full.json --save-dir results/runs/cn241_full
.\.venv\Scripts\python.exe scripts/eval_cn_scope.py
.\.venv\Scripts\python.exe scripts/eval_cn_domain.py
```

两个压缩包用 `scripts/pdl.py` 下载（Mendeley 直链要带 `User-Agent`，单线程只有约 24 MB/min）：

```powershell
.\.venv\Scripts\python.exe scripts/pdl.py --url "<train600x600.zip 的 file_downloaded 链接>" --out data/external/cnfood241_train600x600.zip --threads 12
.\.venv\Scripts\python.exe scripts/pdl.py --url "<val600x600.zip 的 file_downloaded 链接>" --out data/external/cnfood241_val600x600.zip --threads 12
```

## 5. 实验结果

| ID | 模型 / 策略 | 颜色增强 | Test Acc | Test Macro-F1 | Proxy Acc | Cross-domain Gap | Params (M) | MACs (G) | 训练时长 (min) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E1 | ResNet-18 · 冻结 | 否 | 84.44% | 84.43% | 64.00% | 20.4 pt | 11.19 | 1.82 | 4.0 |
| E2 | ResNet-18 · 冻结 | 是 | 84.08% | 84.04% | 64.30% | 19.8 pt | 11.19 | 1.82 | 5.6 |
| E3 | ResNet-18 · 解冻最后阶段 | 否 | 89.74% | 89.76% | 64.00% | 25.7 pt | 11.19 | 1.82 | 3.8 |
| E4 | ResNet-18 · 解冻最后阶段 | 是 | 90.54% | 90.55% | 66.00% | 24.5 pt | 11.19 | 1.82 | 5.9 |
| E5 | MobileNetV3-Small · 解冻最后阶段 | 是 | 81.92% | 81.94% | 57.20% | 24.7 pt | 1.54 | 0.06 | 4.9 |
| E6 | ResNet-18 · 随机初始化（全网络） | 否 | 66.04% | 65.71% | 35.60% | 30.4 pt | 11.19 | 1.82 | 7.4 |

推理耗时（FP32，batch=1，预热 10 次后取 50 次均值）：

| ID | 模型 | GPU 单张 (ms) | CPU 单张 (ms) | GPU FPS |
| --- | --- | --- | --- | --- |
| E1 | ResNet-18 · 冻结 | 3.39 | 16.78 | 295 |
| E2 | ResNet-18 · 冻结 | 3.20 | 15.52 | 312 |
| E3 | ResNet-18 · 解冻最后阶段 | 3.79 | 17.10 | 264 |
| E4 | ResNet-18 · 解冻最后阶段 | 3.70 | 17.04 | 270 |
| E5 | MobileNetV3-Small · 解冻最后阶段 | 5.77 | 9.04 | 173 |
| E6 | ResNet-18 · 随机初始化（全网络） | 4.36 | 16.19 | 230 |

图表位于 `results/figures/`：训练曲线、对比柱状图、测试集与代理域混淆矩阵、Top-3 预测样例、Grad-CAM、可靠性图（校准）、复杂度对比、混合餐盘阈值曲线（`mixed_threshold.png`）、开集门控分布（`openset_gate.png`）与网页截图（`demo_ui.png`、`demo_mixed_preview.png`、`demo_out_of_scope.png`、`demo_wide.png`、`demo_public.png`、`demo_public_qr.png`、品牌热量面板 `demo_brand.png`），116 类扩展的缩放对比（`wide_scale.png`）与食堂 20 道模式的页面截图（`demo_cn.png`）。

### 5.1 置信度校准（温度缩放）

深度网络普遍**过度自信**，页面上的"概率"若直接当可信度用会误导。用 Guo et al. (ICML 2017) 的温度缩放：在**验证集**上拟合单个温度 `T`（最小化 NLL），推理时用 `softmax(logits / T)`。`T` 不改变预测类别，只改变置信度，因此 Acc / Macro-F1 不变、ECE 下降。

```powershell
python scripts/fit_temperature.py --all      # 或 --run results/runs/<实验名>
```

结果写入各 run 的 `calibration.json` 与汇总表 `results/tables/calibration.json`；网页服务启动时会自动读取（存在即生效，不存在则 T=1），健康检查接口会返回当前温度。可靠性图中实线为校准前、虚线为校准后。

### 5.2 用真实照片评估

代理域再像也不是真实拍摄。`scripts/eval_real_photos.py` 支持两种布局：

```powershell
# A) 每个类别一个子目录（推荐）
python scripts/eval_real_photos.py --data data/real_photos --ckpt results/runs/resnet18_last_stage_aug_f101n/best.pt
# B) CSV 清单：path,label（label 用英文类名）
python scripts/eval_real_photos.py --manifest data/real_photos.csv
```

脚本会按 EXIF 修正手机照片方向，输出 Top-1 / Top-3、每类样本数与错分清单，写 `results/tables/real_photos.json`。手机随手拍 10–20 张/类即可看出代理域评估与真实场景的差距。

### 5.3 混合餐盘（多标签，20 道西餐 + 20 道食堂菜 + 米饭，41 类）

单标签 softmax 无法表达"盘子里既有薯条也有鸡翅"。做法是把几张图合成到一块盘面（分格托盘 / 斜切 / 三扇区，或一大块主菜上加小块贴片，接缝用羽化去掉黑角），用同一个 ResNet-18 结构、把最后的 softmax 换成 41 个 sigmoid，以 BCE 训练：

- 类别表是 **20 道西餐（Food-101）+ 20 道食堂家常菜 + 米饭**（5.7 那 20 道；权重顺序 0–19 西餐、20–40 食堂，米饭在第 41 位）。前 40 个位置与旧的 40 类头逐项相同，所以同一个 loader 同时吃得下 40 类和 41 类的权重，旧权重不作废。加米饭是因为一张食堂四格托盘里米饭永远占一格，旧头根本没有这个类，只能把白米饭判成"包子"或"冰淇淋"。
- 训练池 29,528 张单菜图：西餐 `splits/train` 12,000 + 食堂 `cn241_22/train` 的 21 道 17,528（只有 `cn241_22` 这个划分带 rice；「其它中餐」桶不进拼盘，否则一张糊图会被当成"一样菜"）。每个训练盘现场合成，样数按 1 / 2 / 3 / 4 = 25% / 35% / 28% / 12%。
- **布局是这一轮的关键**：v1 只有斜切和贴片两种，模型从没见过"格子"这种结构，所以真实四格托盘（米饭 / 番茄虾仁 / 番茄炒蛋 / 干煸豆角）整张进去只回一样菜。v2 让一半训练盘是**分格托盘**——圆角外框、中间一条塑料肋、菜按格贴、颜色和噪声都现场随机——模型才开始同时报出三到四样。
- **41 行头从前 40 行继承**：从 `resnet18_multilabel_plate40/best.pt` 热启动，前 40 行分类头照抄、第 41 行（米饭）从零学，其余张量原样复制；只解冻最后阶段，batch 32、lr head 1e-3 / backbone 1e-4、约 270 s/epoch。实测 5 epoch 最好（val F1 59.8%），再续训 3 epoch 反而掉到 56–58% 且阈值被推到 0.50–0.65，所以部署的就是这 5 个 epoch 的权重。
- 验证盘 1,200 个（西餐 600 + 食堂 600，确定性合成，种子 1234 / 4321），另有 300 个食堂代理盘、80 个真实食堂照拼的盘做旁证，以及 200 个**三到四样的托盘盘**专门量四格场景——真实照那一组只进报告，不参与挑阈值。
- 推理做**翻转增强**（原图与水平翻转各跑一次，逐类取较大分数），再用**每类各自校准的阈值**判断是否算盘中一部分（最多 4 样）；低于 10% 的分数一律不显示，一样都不过线时返回空列表并提示"换角度 / 切到单菜识别"，不再硬给一个 4% 的答案。上限从 3 提到 4 是因为四格托盘的正确答案就是四样。
- **整帧 + 四格合并**（`merge_cell_parts`）：一张图先把整帧读一遍，再把 2×2 四格各读一遍（四格朝外留 4% 帧宽高，保住塑料肋；裁太紧实测掉 6 个点）。只有当**整帧和格子都报出至少两样菜**时才改用「以格为准、再补回整帧里分数仍 ≥ 0.90 的样」，格子的 top-1 必须过自己那类的阈值且 ≥ 0.55 才算数；单菜盘、没有格的盘面一律维持原答案。实测三到四样的盘：整盘完全正确 6.5% → **14.5%**，菜召回 51.4% → 53.6%，每盘报 2.71 → 2.78 样；17 张西餐/烘焙示例盘 11.8% → **35.3%**；单菜测试集 76.7% / 74.3% 一点没动。代价是一次前向 5 张图：474×355 的照片从 10.2 ms 到 21.2 ms，1707×1280 的从 25.1 ms 到 103.3 ms。
- **清单外中餐不硬套西餐名**（`CELL_MERGE_OFFLIST = 0.99`，`without_offlist`）：41 类头的西餐半边只有 20 道 Food-101，清单外的中餐在它那里**没有正确答案**——麻婆豆腐那张整帧自己就给披萨 0.75 + 甜甜圈 0.27，四格再把分数放大到 98.5% / 98.3%、合计 851 kcal。所以整帧与四格合并之后先问一遍食堂 22 路头（六视图融合后验）：「这一盘整体像不像『其它中餐』」；≥ 0.99 时把结果里的**西餐部分全部删掉**（食堂部分保留，真实托盘两半可以共存），删空了就返回空列表并提示「更像清单外的中餐，切到单菜识别看近邻」，不再硬套西餐名字。实测代价很小：三到四样的托盘盘 15.0% / 55.3% 一点没动，食堂盘、17 张示例画廊、食堂单菜全不变；西餐盘整盘 17.0% → 16.5%、召回 58.8% → 55.4%，西餐单菜 76.7% → 76.0%（同一道规则也会误删极少数真西餐盘上的近类，这是刻意换来的）。真实四格托盘那张的分数是 0.9829，**不到 0.99 所以不触发**，答案仍是米饭 + 农家小炒肉 + 西红柿炒鸡蛋。
- 这条规则为什么用六视图而不是单视图：单视角在真实四格托盘上会给出 0.9954（会误伤），六视图是 0.9829；单视角在纯西餐盘上过 0.99 的比例也是六视图的两倍。
- **区域复核补回漏检**（`refine_with_region_parts` + `infer_mixed_regions`）：41 类多标签头在真实拼盘上仍常只报 1 样或把整盘读错。整帧/四格合并之后，再用单菜五模型集成对整张图和上/下/左/右四个半图各看一遍，取每窗 top-1 ≥ 0.55 的西餐候选去重排序；只有区域候选至少 2 类，且至少一类与当前结果重合（或当前结果只有 1 样且概率 < 0.65）时才接管，区域票 ≥ 0.90 的当前样保留、最多 4 样，否则保持原结果。为防止把单菜照片拆成多道菜，整帧只有 1 样且原判概率 ≥ 0.65 时，若单菜模型整帧 top-1 置信 ≥ 0.95 则不接管；整帧置信 < 0.95（含牛排 + 薯条真实反馈图的 0.919）仍可复核，弱原判（< 0.65）且区域 top 类与原判相同时也不拆。代价：混合页多 5 个窗口 × 5 模型 × 6 视图，GPU 约 0.26 s，CPU 更慢；真实托盘空盘 005/007 仍会误报。300 张西餐单菜照（区域复核会误拆单菜）F1/整盘正确率从 81.43/67.33 提到 84.05/74.00，仍略低于不启用区域复核的 83.90/76.00；tray34 62.11/15.00、west23 62.88/22.50、cn23 68.58/26.50、gallery 71.64/35.29、cn_single 83.12/74.33、real80 56.10/12.50（不加守卫时分别为 62.11/15.00、62.98/23.50、68.58/26.50、71.64/35.29、83.12/74.33、56.36/12.50）。17 张示例盘整盘正确 5 → 6、平均 F1 0.694 → 0.708；8 张真实托盘（41 类管线）P/R/F1 0.364/0.400/0.381 → 0.455/0.500/0.476；用户真实西式拼盘（牛排 + 薯条）报牛排 0.96 + 薯条 0.97，鸡翅 + 薯条（截图紧裁）报薯条 0.99 + 鸡翅 0.57。
- 每部分带 `cuisine`（`western` / `canteen`，米饭算 `canteen`）：中西混搭时页面提示"两份主食容易都算成整份，可以手动把其中一份改成小份"，纯食堂托盘另有说明，热量仍按各自的分量区间相加；每个部分的克数都能单独改，改完调 `/api/mixed/total` 重算合计。

| 指标 | 数值 |
| --- | --- |
| 类别数 | 41（20 西餐 + 20 食堂 + 米饭） |
| 全局检测阈值（验证盘扫描） | 0.40 |
| 每类阈值范围（41 类各自校准） | 0.15 – 0.82 |
| 验证盘 · 每部分 P / R / F1（全部 1,200 盘） | 65.5% / 55.0% / 59.8% |
| 验证盘 · 每部分 P / R / F1（西餐 600 盘） | 62.6% / 51.8% / 56.7% |
| 验证盘 · 每部分 P / R / F1（食堂 600 盘） | 68.4% / 58.2% / 62.9% |
| 逐类阈值之后 · 西餐盘 / 食堂盘 F1 | 57.4% / 63.6% |
| 整盘完全正确（西餐盘 / 食堂盘） | 16.0% / 19.5% |
| 走完 `detect_parts`（含 10% 下限）后整盘正确 | 16.5% / 18.8% |
| 整盘一张都没过线（西餐 / 食堂） | 1.8% / 0.7% |
| 三到四样的托盘盘 · 每部分 P / R / F1 | 66.6% / 52.7% / 58.8% |
| 三到四样的托盘盘 · 整盘完全正确（直接取阈值 / 走 `detect_parts`） | 5.3% / 7.8% |
| 三到四样的托盘盘 · 加四格合并后整盘完全正确 | 14.5% |
| 单菜测试集 Top-1：西餐 test / 食堂 test | 87.5% / 82.4% |
| 单菜照片平均预测部分数（西餐 / 食堂） | 1.11 / 1.05 |
| 80 个真实食堂照拼盘（仅旁证）· F1 / 整盘正确 | 42.6% / 1.3% |

- **和旧的 40 类头比**（`results/tables/mixed_plate40.json` → `mixed_plate_menu.json`，同一批 1,200 个验证盘）：F1 54.5% → **59.8%**，整盘完全正确 10.9% → **17.3%**。最大的一块提升在四格场景：三到四样的盘上 F1 39.1% → **58.8%**、整盘正确 0.7% → 5.3%（加四格合并 14.5%）、每盘报 1.65 → 2.79 样——旧头其实不是"看不出来"，是**根本没有第 41 个类，永远不可能说出米饭**。单菜能力没牺牲：西餐 test 87.6% → 87.5%、食堂 test 81.8% → 82.4%。
- 验证盘那一行有选择泄漏（同一批盘既挑阈值又报数），应把它当上界。食堂盘在同一套全局阈值 0.40 下是 62.9% F1（比西餐盘高，因为食堂托盘里常见「一样主菜 + 米饭」这种更好判的组合），逐类阈值后 57.3%——precision 换 recall 的取舍，不是靠拟合阈值撑起来的。
- **真实照那一行才是部署水平**：80 个真实食堂照拼盘只有 42.6% F1、1.3% 整盘正确，远低于合成盘。真实摆盘的油光、遮挡、米饭压住菜都不在合成分布里；要往上走只能靠 `data/splits/feedback` 攒真实托盘照（见第 6 节反馈闭环），这是当前最大的 gap。
- **合成托盘和真实托盘的差距仍然在**：真实四格托盘照（`data/splits/tray/real_tray_4cells.jpg`）上，合并后能给出米饭 0.99 + 西红柿炒鸡蛋 0.97 + 农家小炒肉 0.67，合计 777 kcal（660–900）/ 550 g，四格里对了两格；番茄虾仁被当成"农家小炒肉"、干煸豆角被当成"黄焖鸡"，这两样在这张图上**换任何切法都认不对**（虾仁不在菜单里，豆角训练样本是盘装整条、这里是塑料盒里的碎豆粒）。所以页面上一律保留"可以单独改"的入口，而不是假装四格全对。
- **另一个入口是分格托盘页**（`/api/tray/predict`，2×2 硬切、逐格送 21 类食堂头）：同一张真实照上给米饭 0.95 / 农家小炒肉 0.79 / 西红柿炒鸡蛋 0.77 / 包子 0.54。它和上面的混合盘合并互为对照——前者只用食堂头、每格独立报，后者是同一个 41 类头一次前向覆盖整帧和四格。
- 示例盘也照出同一个边界：17 张合成示例里整盘完全正确的只有 2 张，加了四格合并到 **5 张**（mix_01 薯条 + 鸡翅、mix_09 蛋糕 + 甜甜圈 + 冰淇淋、mix_13 辣子鸡 + 干煸豆角、mix_15 青椒肉丝 + 鸡蛋羹、mix_17 米饭 + 西红柿炒鸡蛋）。剩下最典型的是 mix_04：想要披萨 + 凯撒沙拉，整帧给「披萨 + 千层面 + 汉堡」，格子又给「甜甜圈 + 松饼」——西餐盘上小份配菜本来就容易被贴片训成甜点；旧文档里"0.89"那个数字来自另一版示例图，已经不适用。
- 每部分热量 = 该类每 100 g 先验 × 该部分重量（份量档或手填克数），整盘区间 = 各部分区间之和，所以区间仍然覆盖做法差异，而不是把点估计简单相加。
- **搭配先验 A/B（已实现、已评测，未上线）**：均匀随机拼盘会教模型「各部分独立打分」，所以汉堡 + 薯条的盘子上会多检出一块牛排。`src/foodcls/plate_prior.py` 给每个类各标一个角色（主菜 / 主食 / 配菜 / 甜点），按角色对给权重（主食-主菜 1.00、主菜-配菜 0.90、主食-配菜 0.75、主菜-主菜 0.55、配菜-配菜 0.50、主食-主食 0.35、甜点-甜点 0.70，中西混搭 0.25，另留 0.02 的兜底让异常搭配仍见得到），`train_mixed.py --pairing-prior` 用它替换 `pair_indices` 的均匀抽样；41 类时主食里多了米饭。**公平比法是同一套 `prior=False` 的验证盘、同一个全局阈值**（`results/tables/pairing_prior_cross.json`，`scripts/eval_pairing_prior.py`）：西餐盘 0.35 → 53.17% → **54.04%**，食堂盘 0.35 → 55.89% → **56.83%**，真实照盘 0.30 → 44.38% → **46.87%**，每档阈值都领先（西 +0.4~1.1、食堂 +0.5~2.9）。但逐类阈值变得不稳（炒青菜被校到 0.68，演示托盘 11 号从 3 样掉到 2 样），净收益不到 1 pt，**暂不上线**，`plate_prior` 默认关闭；prior 头留在 `results/runs/resnet18_multilabel_plate40_prior/` 与 `results/tables/mixed_plate40_prior.json`。
- 复现：`python scripts/train_mixed.py --classes menu --epochs 5 --batch-size 32 --n-train 24000 --n-val 600 --n-canteen 300 --n-real 80 --workers 3 --init-ckpt results/runs/resnet18_multilabel_plate41_tray/last.pt --out results/runs/resnet18_multilabel_plate41_tray2`（`results/runs/resnet18_multilabel_plate41_tray` 是同一条命令的起步权重，从 40 类头热启动、前 5 个 epoch 记在那里）；评估 `python scripts/eval_mixed_plate.py --ckpt results/runs/resnet18_multilabel_plate41_tray2/best.pt`（写 `results/tables/mixed_plate_menu.json` 与 `results/figures/mixed_plate41.png`）；示例图 `python scripts/make_mixed_samples.py`。

### 5.4 不认识的菜：开集门控

20 类 softmax 永远会报一个类，所以拍整只烤鸡（Food-101 里没有这道菜）会得到"烤三文鱼 49%"。直接用置信度阈值不够：烤鸡在单视角下的最高概率是 0.49，落在正常菜品的中段。有效的信号是**换取景后是否还认同一道菜**——把同一张图按三种裁剪各跑一次（训练时的 Resize256+CenterCrop224、整帧压成 224×224、Resize288+CenterCrop224），正常菜品三次都稳定，不认识的菜会来回改判。取三个视角里**最差的 top-1 概率**作为稳健分数：

| 分数 | AUC | 误报率 @ 阈值 0.32 | 检出率（20 个未见类） |
| --- | --- | --- | --- |
| 单视角 top-1（原做法） | 0.822 | 2.9% | 13.0% |
| 三视角最差（采用） | 0.830 | 5.3% | 26.7% |

- 阈值 0.32 取在支持菜品分数的 5% 分位附近：900 张支持菜品（val 400 + 食堂代理 500）里 5.3% 会被标黄，代价可以接受。
- 烤鸡那张图的稳健分数是 0.16（页面实测 0.27，取决于裁剪），远低于 0.32，会被标出来。
- 页面上这是**软警告**而不是硬拒识：标题改成"大概不是这 20 道菜"，每个候选仍显示但标"仅供参考"，并提示整只烤鸡/烤鸭、火锅、家常炒菜都不在这 20 类里。这样既不会在食堂正常菜上拒答，也不会假装认识。
- 复现：`python scripts/eval_openset.py`（约 3 分钟 GPU，结果写 `results/tables/openset_gate.json` 并画 `openset_gate.png`；`--cached` 复用已算好的 npz）。

#### 5.4.1 先问「这张照片里有菜吗」：食物门控

5.4 的稳健分数只回答“是不是这 20 道菜之一”，答不了“这一帧里到底有没有食物”：菜单牌、饮料杯、空托盘在它眼里就是“一道没把握的菜”，131 张真实负样本里有 67 张（51%）照样过 0.32（旧主干口径，换主干后是 57/123）。补一个 512 维池化特征上的线性头（`src/foodcls/foodgate.py`），和分类器共用同一次前向，只多一次点积：

- **数据**：131 张真实非食物照（菜单牌、饮料杯、空托盘、餐巾、人手、包装、垃圾桶、调料瓶、空食堂），对照 3,000 张食物照（Food-101 train 2,000 + 代理域 1,000）。第一批 15 张“负样本”里有 7 张其实是食物（面包卷、沙拉盘、装食物的杯），已改标为跨域正样本，留一法 AUC 从 0.936 提到 0.959。
- **留一法（按负样本类别留出）**：AUC 均值 0.959，最低 hand 0.929、最高 trash_bin 0.997；OOF 负样本 vs 100 张真实菜品 AUC 0.954。
- **操作点**：p_food ≥ 0.20。单开门控拒掉 92/131（70.2%）、真实菜留 96/100；和 5.4 的稳健分数合并（robust < 0.32 **或** p_food < 0.20 才拒）拒 116/131（88.5%）。分类别看：调料瓶 14/14、饮料杯 17/17、垃圾桶 15/15、人手 14/16、包装 14/17、菜单牌 14/18、餐巾 13/16、空食堂 9/10、空托盘 6/8。
- **和主干绑死**：这个头是在 **Food-101N 清洁标注**那版权重（`resnet18_last_stage_aug_f101n`）的池化特征上拟合的；主干换回原来的 Food-101、两个 json 却不动，等于把门控关掉一半。端到端实测（`/api/predict`，123 张真负样本——138 张里 v1 误标的 15 张已剔除）：

| 部署组合 | 负样本被接受 | 真实菜保留 | 真实菜 top-1 |
| --- | ---: | ---: | ---: |
| 旧主干（Food-101）+ 无门控 | 66 / 123 | 95 / 100 | 91.0% |
| 旧主干 + 两个门控 | 43 / 123 | 94 / 100 | 91.0% |
| 新主干（Food-101N）+ 无门控 | 57 / 123 | 96 / 100 | 95.0% |
| **新主干 + 两个门控（现行）** | **2 / 123** | **95 / 100** | **95.0%** |

- 门控不改变真实菜的名次（两个组合都是 95/100），它换掉的是“这张照片里有没有菜”的判断；换主干带来的 +4 pt 来自 Food-101N 本身（见 5.8 的 E7）。
- 剩下 2 张漏网都是被判成 ice_cream 的饮料杯 / 甜品柜（p_food 0.35–0.56）：门控自己也没把握，不是调阈值能解决的，要补这类负样本。
- 复现：`python results/_gate_rebuild.py`（抽 138 张负样本特征）→ `python results/_gate_final.py`（留一法 + OOF，写 `results/tables/gate_oof.json`）→ `python results/_publish_gate.py`（写 `results/tables/foodgate_linear.json` 并复制到 run 目录）→ 起服务后 `python results/_api_sweep.py`（端到端）。部署副本是 `results/runs/resnet18_last_stage_aug_f101n/foodgate.json`，阈值写在文件里，启动时优先用文件里的值。
- **三个模式共用同一道门**：门控读的是窄主干（20 类）的池化特征，而 116 类模式和混合餐盘模式本来就要跑一次窄主干——前者为了 0.20 的后验融合，后者为了算稳健分数——所以把 `food_prob` 传进去是零成本的，没有第二次前向。端到端同一批图（`results/_sweep_wide_mixed_gate.py`，走 HTTP）：

| 模式 | 负样本被接受（接门控前 → 后） | 真实照保留（前 → 后） |
| --- | ---: | ---: |
| 116 类 | 70 / 123 → **8 / 123** | 90 / 100 → 89 / 100 |
| 混合餐盘（门控那一轮用的 40 类头，现部署 41 类头、门控是同一道） | 70 / 123 → **3 / 123** | 89 / 100 → 88 / 100 |
| 单菜 20 类（对照，见上表） | 66 / 123 → 2 / 123 | 95 / 100 → 95 / 100 |

- 代价是同一张真实照（`canteen_real/french_fries/002.jpg`，p_food 0.15）在三个模式里一起被拒：门控对这张本来就没把握，不是接错了位置。
- 混合餐盘模式下门控命中时**不再列出盘里的部分**：在菜单牌、餐巾纸、包装袋上点名几样菜，正是这个头要挡的假阳性，所以 `parts` 直接为空、整盘热量为 0，文案改说“这张照片里没找到菜”。
- 剩下漏网的（宽头 8 张、托盘 3 张）p_food 在 0.28–0.80 之间，和上面那 2 张同类：饮料杯、甜品柜、包装食品，门控自己也没把握，调阈值分不开，要补这类负样本。

### 5.5 116 类扩展：Food-101 + 15 道中餐名菜

课程协议固定了 20 类，食堂之外的菜（北京烤鸭、西班牙海鲜饭、石锅拌饭、越南河粉……）一律落入“大概不是这 20 道菜”。为了扩大覆盖面，另外训了一个 **116 类**模型，作为网页的第三种模式：完整 Food-101 加上 15 道中餐名菜（麻婆豆腐、宫保鸡丁、回锅肉、水煮鱼、东坡肉等）。中餐数据来自 Kaggle 的 [16 Famous Chinese Dishes](https://www.kaggle.com/datasets/patzer0/16-famous-chinese-dishes)，由 `scripts/fetch_kaggle.py` 匿名直下、`scripts/add_chinese_dishes.py` 并入现有划分。

- **数据**：Food-101 的 101 类（每类官方 train 取 650 / 100 张作 train / val、官方 test 取 250 张，共 65,650 / 10,100 / 25,250 张）＋ 16 道中餐名菜 5,792 张实拍（自带 train/val/test；北京烤鸭并入 Food-101 已有的 `peking_duck`，其余 15 类新增）。合计 70,283 / 10,679 / 25,830 张，是 20 类划分（12,000）的 5.8 倍。中文类名、每 100 g 热量与常见份量在 `src/foodcls/classes_wide.py`。
- **训练**：先按原配方把 Food-101 101 类全量微调 10 epochs（头 1e-3 / 主干 2e-4）；再用 `--init` 从这份权重**热启动**，fc 的前 101 行原样复制、新增 15 行随机初始化，以更小的学习率（头 5e-4 / 主干 5e-5）全量微调 4 epochs。label smoothing 0.1，AMP，batch 96。
- **官方 test（116 路）**：单视角 Top-1 80.58% / Top-5 94.39%；三视角 TTA 82.35% / 95.24%。验证集最好一轮 Top-1 76.52%、macro-F1 77.22%。
- **分组**：原 Food-101 的 101 类 TTA 82.16%（25,285 张，含并入的 35 张真实烤鸭图），新增的 15 道中餐 91.19%（545 张）。热启动让旧类几乎不掉点（原 101 类模型为 82.57%），新类则直接可用。
- **校准**：温度 T = 0.82（验证集拟合），官方 test 的 ECE 从 0.101 降到 0.018。
- **开集门控**：116 类仍覆盖不了火锅、麻辣烫等吃法，按与 20 类门控相同的策略，把阈值放在官方 test 三视角最差分数的 5% 分位（n = 1,740，每类 15 张）：p5 = 0.185，取 **0.18**；0.20 会标记 6.1% 的图，0.30 标记 15.8%。页面的第三模式用 0.18。

把 116 类模型与 20 类模型放在**同一套 20 类评分**下比较（116 类模型在 20 个子类上重归一化，才和 20 类模型可比）：

| 模型 | 训练图 | 官方 test（5,000） | 食堂退化照片（1,000） |
| --- | --- | --- | --- |
| 20 类（E4，课程模型） | 12,000 | 90.54% | 66.00% |
| 116 类（本扩展） | 70,283 | 93.82% | 75.50% |

![116 类扩展对比](results/figures/wide_scale.png)

- 两个域上都有提升，退化域提升更大（+9.5 pt 对 +3.3 pt）：更多类别逼着主干学到更通用的纹理/形状特征，对模糊、旋转、JPEG 失真的照片更稳。
- 需要说明的是，两组训练配置并不完全一致（116 类是**全量**微调，20 类只解冻 last_stage），所以这里是“更大数据 + 全量微调”的组合效果，不能把提升全部归因于数据量。
- 中餐这 15 类只有 545 张 test、每类 22–52 张，91.19% 的置信区间较宽（约 ±2.5 pt），且这批图多为摆盘特写，比食堂随手拍更“干净”；它说明的是新增类能被学会，不等于真实食堂域同样高。
- **交互**：20 类模式下如果被门控标成“大概不是这 20 道菜”，结果下方会出现“用 116 类模型再试一次”按钮，点一下就把同一张图交给宽模型，不用为了看一个菜名重新选模式。
- **真实照片上的表现**：100 张自摄食堂照片上，116 类模型全开 Top-1 **71.0%**、限定到 20 类 **89.0%**（Top-5 99.0%）；20 类模型在同一批图上是 94.0%（六视图）。错法很单向——它只要报出 Food-101 的菜基本就对（官方 test 83.3%），错的情况都是中餐类抢走第一名（炸薯条→佛跳墙、披萨→baklava）。所以“发现两个模型分歧就改判”没用：4×5 组 (top-k, 置信阈值) 的重排网格让真实照片只在 −1.0…0.0 pt 之间晃动，因为失败的不是“Food-101 菜被推翻”而是“中餐类赢错了”。
- **后验融合（已上线）**：把 20 类后验映射进 116 维（其余补零）再混合 p = (1−α)·p116 + α·p20。α = 0.2 时真实照片 71.0% → **79.0%**（修对 8 张、改错 0 张，McNemar p = 0.008），Food-101 官方 test 83.3% → 87.4%（修对 205 / 改错 3），代价是中餐 test（20,830 张）82.9% → 81.9%（改错 212 / 修对 0）。页面第三模式默认 α = 0.2，改变量 `FOODCLS_WIDE_FUSE`（设 0 关掉融合），`/api/health` 里的 `wide_fuse` 会显示当前值。
- 复现：

```powershell
python scripts/fetch_kaggle.py --dataset patzer0/16-famous-chinese-dishes --out data/external/16chinese.zip
python scripts/add_chinese_dishes.py                    # 解压 16 道中餐，按自带划分并入 data/wide/splits
python scripts/prepare_wide_data.py                    # Food-101 101 类 train/val/test 划分
python scripts/train_wide.py --epochs 10 --batch-size 96 --workers 6 --out results/runs/resnet18_food101
python scripts/train_wide.py --epochs 4 --init results/runs/resnet18_food101/best.pt --lr-head 5e-4 --lr-backbone 5e-5 --out results/runs/resnet18_food101_cn116
python scripts/eval_wide_candidate.py --ckpt results/runs/<run>/best.pt --skip-tta   # 候选权重同一套评分
python scripts/compare_wide_backbones.py               # 三个候选的对照表（5.5.1）
python scripts/eval_wide_groups.py --run results/runs/resnet18_food101_cn116   # 单视角/TTA/ECE/分组
python scripts/eval_wide_domain.py                     # 与 20 类模型在同一套 20 类评分下对比
python scripts/eval_wide_gate.py                       # 116 类门控阈值（5% 分位）
python scripts/eval_wide_real.py                       # 100 张真实照片上的 116 类 Top-1/5
python results/_rerank_grid.py && python results/_rerank_fuse.py   # 重排网格与后验融合的 α 扫描
python scripts/make_wide_figure.py                     # 画 wide_scale.png
```

> 注：`train_wide.py` 结尾会用 DataLoader worker 再跑一遍 test，在 Windows 上曾因共享内存段耗尽报 `RuntimeError: Couldn't open shared file mapping ... error code: 1455`（该处已降到 2 个 worker）。对 116 类划分，这一步要处理 25,830×3 个视图、约 40 分钟，所以实际指标由 `eval_wide_groups.py` 单独重算（8 worker 一次解码三视图），用的仍是同一套温度缩放与 TTA。

### 5.5.1 宽头要不要也跟着换主干：一次否定的实验

第四轮把 20 类那条线的主干换成了 Food-101N 清洗标签重训的 resnet18（见 5.4.1），于是很自然的问题：116 类的宽头要不要也从这份主干出发？好处看着很直接——整个应用只剩一个主干家族，部署和排查都省事；而且 15 道中餐每类只有几百张，起点强一点也不亏。

试了三种配方，都用 `scripts/eval_wide_candidate.py` 打分（同一套代码、同一套温度缩放、单视角），和现役权重逐行对比：

- **(a) 只用 20 类 f101n 权重热启动**：fc 的 20 行按类名搬进 116 行头，其余 96 类随机初始化，6 epochs，lr 头 1e-3 / 主干 1e-4。
- **(b) 混合热启动**：主干来自 f101n，116 行分类头整个来自现役宽头，同样 6 epochs。这一组把「主干」单独隔离出来，是真正的 A/B。
- **(c) 在 (b) 上续训 4 epochs**（共 10，学习率重启到 5e-4）：验证集 macro-F1 76.68%，比 (b) 的 77.12% 还低，训练集已到 95.15%——过拟合，弃用。

| 指标（单视角，%） | 现役（Food-101 头热启动） | (a) 只用 f101n | (b) 混合热启动 |
| --- | --- | --- | --- |
| 官方 test Top-1（116 路） | **80.58** | 79.36 | 79.46 |
| 官方 test Top-5 | 94.39 | 94.67 | 94.56 |
| 官方 test macro-F1 | **80.77** | 80.12 | 80.30 |
| 官方 test ECE（校准后） | 1.84 | **1.36** | 1.44 |
| Food-101 分组 Top-1 | **80.40** | 79.11 | 79.21 |
| 中餐 15 类分组 Top-1 | 88.99 | 91.01 | **91.19** |
| 20 类协议 test（限定 20 类） | 93.82 | **94.60** | 94.24 |
| 20 类协议 test（116 路全开） | **82.46** | 81.24 | 81.50 |
| 食堂退化照片（限定 20 类） | **98.20** | 97.60 | 96.70 |
| 食堂退化照片（116 路全开） | **95.50** | 90.20 | 89.60 |
| 100 张真实食堂照（限定 20 类） | 89.00 | 94.00 | **95.00** |
| 100 张真实食堂照（116 路全开） | 71.00 | 74.00 | **73.00** |

结论是**不换**，理由按重要性排：

1. **f101n 只认识那 20 道菜，(a) 等于让另外 96 个 Food-101 类从头学**。现役宽头是从 101 类 Food-101 头热启动的，101 行都是「有知识的」；(a) 只有 20 行有知识。Food-101 分组 −1.3 pt、整体 Top-1 −1.2 pt 就是这笔账。
2. **(b) 把主干这个变量单独隔离后，f101n 主干本身也不占优**：Food-101 分组 −1.2 pt、整体 −1.1 pt、食堂退化照片（116 路全开）−5.9 pt。f101n 的好处（20 类的标签更干净）在 116 路判别里太窄，抵消不了它在其余 96 类上的差别。
3. **它换掉的恰恰是页面最常出错的那一格**：食堂退化照片上「116 路全开」从 95.5% 掉到 89.6%，也就是脏一点、糊一点的西餐照更容易被拽进中餐类——用户看到的就是「一盘薯条被判成麻婆豆腐」。真实照片（100 张手标）那 +6 pt 是真的，但它是限定 20 类口径，且样本量只有 100，±4 pt 级别的差别不足以下注。
4. 顺带一提，(a)/(b) 的中餐分组都涨了约 2 pt（88.99 → 91.19），说明 f101n 的干净标签对那 15 道菜确实有用；真要吃到这 2 pt，应该只在中餐子集上动手，而不是整套 116 路一起换——这留作以后的事。

所以现役宽头（`results/runs/resnet18_food101_cn116/best.pt`）保持不变；这一轮留下的是度量工具和一个真 bug 的修复：`--init` 原来按**位置**把前 20 行搬进 116 行头，而 `WIDE_CLASS_NAMES[:20]` 与 `CLASS_NAMES` 顺序不同（前者字母序），整排错位；现在改成按类名搬，并且支持 `--init a.pt,b.pt@head`（逗号分隔按顺序加载，`@head` 表示只搬分类头、不动主干）。这几条由 `tests/test_warm_start.py` 的 4 个用例钉住。

复现：

```powershell
python scripts/train_wide.py --epochs 6 --batch-size 96 --workers 2 --lr-head 1e-3 --lr-backbone 1e-4 `
  --init results/runs/resnet18_last_stage_aug_f101n/best.pt --out results/runs/resnet18_cn116_f101n
python scripts/train_wide.py --epochs 6 --batch-size 96 --workers 2 --lr-head 1e-3 --lr-backbone 1e-4 `
  --init "results/runs/resnet18_last_stage_aug_f101n/best.pt,results/runs/resnet18_food101_cn116/best.pt@head" `
  --out results/runs/resnet18_cn116_f101n_hybrid
python scripts/eval_wide_candidate.py --ckpt results/runs/resnet18_cn116_f101n_hybrid/best.pt --skip-tta `
  --out results/tables/wide_candidate_hybrid.json
python scripts/compare_wide_backbones.py                # 汇总成上表（results/tables/wide_backbone_compare.json）
```

> 注：跑这一串之前先把电源接上。笔记本用电池时 GPU 被功耗墙压到 19 W、SM 利用率 15%，一个 epoch 从 235 s 变成 25 分钟还没跑完；接上电源后同样的命令 235–360 s/epoch 正常收敛。

### 5.6 连锁品牌热量参考（麦当劳中国官网）

课程先验描述的是“家常做法”的平均值（炒饭 175 kcal/100 g 这类），对快餐类菜品误差偏大：一个汉堡可能是 294 kcal 的吉士汉堡，也可能是 707 kcal 的培根安格斯厚牛堡，两者差 2.4 倍。官网公布的每份实测值正好补上这一块。

- **数据**：`scripts/fetch_brand_nutrition.py` 抓麦当劳（中国）官网营养计算器（https://www.mcdonalds.com.cn/nutrition_calculator）页面里的内嵌 JSON，得到 89 项、8 个类别（汉堡和卷 13、小食 8、甜品 9、饮品 12、早餐 16、McCafé 23、500 大卡套餐 2、开心乐园餐 6）。字段为每份克重、千焦、蛋白、脂肪、碳水、钠；kcal 按千焦 / 4.184 换算，并同时给出每 100 g 热量。落盘 `data/external/brand_menu.json`（schema 1，含 generated_at 与来源 URL）。`--check` 只校验已有文件（行数下限、50–3000 kcal、10–2000 g），不联网。
- **只有麦当劳**：肯德基中国官网没有可机读的营养表（交互查询、无结构化数据），所以不编造数字。`src/foodcls/brands.py` 的类映射也只引用真实抓到的条目，缺的会跳过而不是补一个相近的。
- **映射**：汉堡 → 巨无霸 / 板烧鸡腿堡 / 麦辣鸡腿汉堡 / 双层吉士汉堡 / 吉士汉堡包；薯条 → 脆脆薯条 / 薯条；鸡翅 → 麦辣鸡翅 / 薄皮焦香 V 翅；冰淇淋 → 圆筒冰淇淋 / 奥利奥麦旋风 / 朱古力新地。每类最多展示 3 条。
- **界面**：每个候选菜品下方多一行蓝色小字的“连锁参考”，例如薯条 → 脆脆薯条 279 kcal（103 g · 271 kcal/100g）；结果区下方另有可展开的“连锁品牌热量参考”面板，89 项按类别分组，支持菜名搜索与分类筛选，每行显示份量、三大营养素、热量与每 100 g 热量。混合餐盘的每一部分也有对应的一行。
- **口径**：品牌数据只作“同样一份在连锁店大概多少”的对照，不参与本项目的区间计算——区间仍由 `k_c × m_c` 与 ±15%（Top-1 低于 0.55 时再 +10%）给出，填了克数则只用 `k_c × 克数 / 100`。
- **局限**：配方与份量会随门店/地区调整；菜单项与食堂菜品也不是同一道菜（麦当劳薯条是细薯，食堂可能是薯角），所以只用于量级对照。抓取日期见 `brand_menu.json` 的 `generated_at`。
- 复现：

```powershell
python scripts/fetch_brand_nutrition.py           # 抓取并写 data/external/brand_menu.json
python scripts/fetch_brand_nutrition.py --check   # 只校验行数与合理性
```
### 5.7 把清单补成食堂真正会出现的菜：CNFOOD-241 的 20 道家常菜

前面的 116 类看着热闹，落到食堂窗口还是不对味。固定的 20 类全是 Food-101 的西餐，"中餐"只有 `fried_rice`、`dumplings`、`ramen` 三个名字，图片还多来自欧美外卖店；5.5 节补的 15 道则是佛跳墙、东坡肉、西湖醋鱼这类宴席名菜。结果是端一盘西红柿炒鸡蛋、酸辣土豆丝或者红烧肉去拍，模型只能硬塞成麻婆豆腐、佛跳墙——而且置信度不低，不是"拿不准"，是"很自信地答错"。这一节就是为了让清单里出现食堂真正天天有的菜。

**数据。** CNFOOD-241（241 类、191,811 张、约 10.5 GB，公开在 Mendeley Data，数据集编号 `fspyss5zbb`），覆盖的正好是食堂菜单的形态：麻婆豆腐、酸辣土豆丝、地三鲜、西红柿炒鸡蛋、糖醋排骨、可乐鸡翅、红烧肉、炒面、包子、馒头都有。从中挑 20 道食堂最常见的：

| 中文 | slug | 中文 | slug |
| --- | --- | --- | --- |
| 酸辣土豆丝 | `hot_sour_potato` | 地三鲜 | `di_san_xian` |
| 手撕包菜 | `hand_torn_cabbage` | 炒青菜 | `stir_fried_greens` |
| 干煸豆角 | `dry_fried_beans` | 西红柿炒鸡蛋 | `tomato_egg` |
| 鸡蛋羹 | `steamed_egg` | 糖醋排骨 | `sweet_sour_ribs` |
| 可乐鸡翅 | `cola_wings` | 白斩鸡 | `boiled_chicken` |
| 黄焖鸡 | `braised_chicken` | 辣子鸡 | `spicy_chicken` |
| 红烧肉 | `braised_pork` | 水煮肉片 | `boiled_pork` |
| 糖醋里脊 | `sweet_sour_pork` | 农家小炒肉 | `farmhouse_pork` |
| 青椒肉丝 | `pepper_pork` | 木须肉 | `mu_xi_pork` |
| 包子 | `baozi` | 炒面 | `fried_noodles` |

官方发布拆成两个压缩包：`train600x600.zip`（9,314,251,486 字节）与 `val600x600.zip`（1,153,239,586 字节），类别名在 `class_name.xls`。这里把 `train` 包当成全部数据：从中抽 21,043 张，按 9:1 切成训练 16,717 / 验证 1,864；`val` 包的 2,462 张原封不动当测试集，训练全程没碰过。每类训练样本 660–1,239 张。唯一的短板是白斩鸡：整个数据集只有 248 张（训练 223 / 验证 25 / 测试 34），所以它的数字只能当参考。

**训练。** 从 5.8 节 E7（Food-101N 清洁标注微调）那版权重（`results/runs/resnet18_last_stage_aug_f101n/best.pt`）热启动，解冻最后一个阶段加新的 20 路分类头，8 个 epoch，batch 64，AdamW（头 1e-3、主干 2e-4，weight decay 5e-4），label smoothing 0.1，余弦退火，AMP。8 GB 的卡上 205 s/epoch，整轮 28 分钟。按验证集准确率存最优，之后在验证集上拟合温度缩放（LBFGS，得到 `T = 0.726`），checkpoint 里连同类别表一起存下。

**结果。** 验证 88.25%，测试 Top-1 87.73%、Top-5 98.38%，校准后 ECE 2.36%（校准前验证集 7.99%）。

| 项目 | 数值 |
| --- | --- |
| test Top-1 / Top-5 | **87.73% / 98.38%** |
| 校准后 ECE | 2.36%（T = 0.726） |
| 平均 Top-1 置信度 | 0.893 |
| 每类最差 | 农家小炒肉 71.9%、糖醋排骨 72.5%、白斩鸡 76.5%（仅 34 张） |
| 每类最好 | 干煸豆角 98.2%、酸辣土豆丝 96.7%、西红柿炒鸡蛋 96.7% |

弱项有规律：农家小炒肉、青椒肉丝、木须肉都是"肉丝 + 配菜"的炒菜，同一盘换个切法就能互相串；糖醋排骨和糖醋里脊共享"糖醋 + 挂汁"的视觉特征；白斩鸡则是样本量的问题。为了确认 8 个 epoch 不是欠拟合，又用一半学习率续训了 10 个 epoch，测试只有 87.29%，没有超过，所以线上用的是 8 个 epoch 这一版（`results/runs/cn241_full/best.pt`）。

**门控。** 沿用前两个模式的做法：对每张图取三视角（原图、镜像、多尺度）最大值中的最小值当"最差视角分数"，低于阈值就回"这道菜不在 20 道清单里"。阈值在两组图上定：清单内是 20 类测试图各取 40 张（白斩鸡只有 34 张，共 794 张），清单外是 116 类测试集里不属于这 20 道的菜各取 8 张（共 320 张），两边都先过温度校准。

| 阈值 | 清单内保留 | 清单外挡掉 |
| --- | --- | --- |
| 0.30 | 97.9% | 22.2% |
| 0.35 | 96.6% | 33.4% |
| **0.40** | **94.8%** | **43.4%** |
| 0.45 | 92.4% | 53.4% |
| 0.55 | 85.0% | 66.9% |

取 0.40，即清单内分数的 5% 分位（0.396），和单菜模式、116 类模式用的是同一个误报预算，三个模式的门控口径因此一致。清单内均值 0.832，清单外均值 0.495、中位数 0.425——两个分布分得开，但重叠区不小，这从"只挡掉 43%"也能看出来。（换成 21 类后这条规则和阈值都改了，见 5.7.1；现行版本是 5.7.9 的 22 类，这张表留着说明 20 类版本的来历。）

**双头交叉验证（veto）。** 20 类分类头只会在这 20 个名字里挑，所以清单外的中餐（麻婆豆腐、北京烤鸭、酸菜鱼）也会被自信地塞进某道菜。第三套权重（116 类宽模型，见 5.5）恰好认识这 15 道中餐，于是拿它当「第二意见」：宽头的**原始**后验（不做与 20 类的融合，免得两头互相认同掩盖分歧）里，若某道不在 20 道清单里的中餐 ≥ 0.50、且不低于食堂头的分数 − 0.02，就推翻食堂头的结论，页面改说「这张大概不在 20 道清单里」。一共 13 类可 veto（麻婆豆腐、宫保鸡丁、水煮鱼、酸菜鱼、西湖醋鱼、清蒸鲈鱼、北京烤鸭、汤包、饺子、春卷、炒饭、拉面、狮子头），故意排除糖醋里脊（就是 20 类里那道糖醋里脊）和回锅肉（和农家小炒肉常常是同一盘）。代价很小：清单内接受 94.8% → 94.4%（2,462 张里只误伤 0.5%），清单外中餐的误接受从 71.1% 降到 40.0%。它挡得住北京烤鸭、麻婆豆腐、酸菜鱼，挡不住宫保鸡丁（宽头只领先 0.005，差一点才触发）和「饺子/汤包 → 包子」——这正是 5.7.1 要补的洞。

**已知局限（写在前面）。** 拿 100 张真实食堂照（`data/splits/canteen_real`，都是本校窗口的西餐：披萨、薯条、寿司等）喂给这个模型，只有 **50%** 被判为"不在清单里"，剩下的会被硬套成炒面、包子之类。原因很直接：这 20 类全是中餐，西餐在它的特征空间里没有"正确的出口"，最近的邻居就是某道炒菜。所以第 4 个模式在网页上**只能手动切换**（2026-11 加了拒识后换标签的按钮，规则与实测见 5.7.5）；要自动判断"这是一盘西餐还是中餐"，得再训一个域分类头，那是另一件事（第 6 节有说明）。（5.7.1 的 21 类版本把这个比例提到 79%，5.7.9 的 22 类 + 新域头顶到 90%，但同一批照片的类别判断依然不可靠——域的问题还是得靠域分类头。）

**复现。**

```powershell
# 1) 下载两个压缩包（约 10.5 GB，官方 Mendeley 直链，需要 User-Agent）
.\.venv\Scripts\python.exe scripts/pdl.py --url <train600x600.zip 的 file_downloaded 链接> --out data/external/cnfood241_train600x600.zip --threads 12
.\.venv\Scripts\python.exe scripts/pdl.py --url <val600x600.zip 的 file_downloaded 链接> --out data/external/cnfood241_val600x600.zip --threads 12
# 2) 抽 20 类：train 包 9:1 切分，val 包全部做 test
.\.venv\Scripts\python.exe scripts/prepare_cn241.py --class-xls data/external/cnfood241_class_name.xls --train-zip data/external/cnfood241_train600x600.zip --val-zip data/external/cnfood241_val600x600.zip --out data/splits/cn241_full
# 3) 训练（8 GB 显存，约 28 分钟）
.\.venv\Scripts\python.exe scripts/train_cn241.py --mode finetune --data-root data/splits/cn241_full --classes results/tables/cn241_classes_full.json --init results/runs/resnet18_last_stage_aug_f101n/best.pt --epochs 8 --batch-size 64 --workers 4 --out results/tables/cn241_full.json --save-dir results/runs/cn241_full
# 4) 门控阈值与真实照行为
.\.venv\Scripts\python.exe scripts/eval_cn_scope.py
.\.venv\Scripts\python.exe scripts/eval_cn_domain.py
```

许可提醒：CNFOOD-241 以 CC BY-NC 3.0 发布，且其部分图片源自 ChineseFoodNet，**仅限非商业用途**；数据集本身只在本机做实验，不随代码分发，详见 `NOTICE`。

#### 5.7.1 让模型学会说「这是别的中餐」：第 21 类

> 本节是**第一版**（Food-101N 主干）的测量与推理，数字保留作对照；现行版本换成 241 类预训练主干，见 5.7.3。

20 类模型有个结构性问题：清单外的中餐没有「出口」。端一盘宫保鸡丁进去，它只能在 20 个名字里挑最像的那个，答成辣子鸡、置信度 98%——上面那套双头交叉验证能挡掉一部分，但宫保鸡丁差 0.005 就漏了。根子不在阈值，在于模型从来没有被允许回答「这不是清单里的菜」。这一节把它训成第 21 类。

**数据。** 从 CNFOOD-241 剩下的 175 个类里抽「别的中餐」拼成 `other_cn` 桶，每类最多 12 张（防止几个大类主导桶的后验）：训练 2,100 / 验证 350 / 测试 1,396，与 20 类硬链接拼成 `data/splits/cn241_21`（训练 18,817 / 验证 2,214 / 测试 3,858）。`scripts/prepare_cn241_other.py` 排除了三块：20 道本菜、17 个西式/甜点类（汉堡、披萨、蛋糕——那属于「别的菜系」），以及 29 个留出类（宫保鸡丁、麻婆豆腐、北京烤鸭、饺子……），后者单独放进 `data/splits/cn241_21_ood`，专门当「训练时从没见过的清单外中餐」。

**训练。** 流程与 5.7 完全一致（热启动、8 epoch、batch 64、AdamW、label smoothing 0.1），只是分类头 21 路；8 GB 卡上 340–380 s/epoch，整轮约 45 分钟。最优在 epoch 7，验证 81.89%，`T = 0.827`。

**代价。** 多一类就多一份混淆：测试 Top-1 87.73% → 75.40%（Top-5 97.49%），清单内 20 类的单视图平均 87.52% → 83.66%。掉得最多的是白斩鸡 76.5% → 58.8%（测试集只有 34 张）、木须肉 95.9% → 83.5%、糖醋排骨 72.5% → 64.1%、青椒肉丝 78.6% → 70.2%。桶自己的召回 59.2%——它学会了「这不在 20 道里」，但没学会「那到底是哪道」。

**门控要重写。** 桶会分走一部分概率，原来那套「最差视角分数」就会把清单内的菜一起压到线下：同一个 0.34 的阈值，清单内接受率从 94.4% 掉到 87.6%。所以先按视角把桶的质量扣掉、再取最差：

    robust = min_v max_c p_v(c) / (1 - p_v(other))

阈值取验证集清单内照片这个分数的 5% 分位（0.3445），和前面几个模式同一个误报预算。桶另有独立的一道闸：`p(other) >= 0.40`，或者桶直接夺冠，就判「不在清单里」。13 类宽头否决（5.5、5.7）保持不变。

| 规则 | 清单内保留 | 清单外中餐（360 张） | 其它中餐（808 张） | 没见过的中餐（232 张） | 真实西餐照（100 张） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 20 类 + 13 类否决 | 94.4% | 40.0% | 52.2% | — | 44.0% |
| 21 类，门控只看扣桶分数 | 94.4% | 35.3% | 46.7% | 55.2% | 42.0% |
| **21 类，扣桶分数 + 桶**（上线） | **91.3%** | **24.2%** | **20.4%** | **32.3%** | **21.0%** |

除第一列，表里都是「仍被当成本清单的菜接受」的比例，越低越好。清单内让掉 3 个百分点，换清单外中餐从四成降到两成多、真实西餐照（披萨、薯条这类，本来就不该由这个模式回答）从 44% 降到 21%。分菜看：麻婆豆腐 8.3%、宫保鸡丁 8.3%、北京烤鸭/西湖醋鱼/清蒸鲈鱼/春卷/炒饭 0%、酸菜鱼 4.2%、拉面 12.5%、狮子头 12.5%、水煮鱼 25%；这些以前全靠「长得很像某道菜」混过去。

**还是漏的。** 饺子 66.7%、汤包 54.2% 仍被判成包子，回锅肉 79.2%、糖醋里脊 91.7% 被判成农家小炒肉/糖醋排骨。这不是「不会拒绝」，是「长得真的太像」：包子类的训练图里混着大量饺子、汤包形态，回锅肉和农家小炒肉都是「肉片 + 青椒/蒜苗 + 红油」。要彻底分开只能补拍这两组、或者把桶拆成更细的语义类（面点/川菜/…），那是后续工作。另外 91.3% 也意味着每 11 张支持的菜就有 1 张被劝去 116 类模式，这是这次改动的实际代价。

**复现。**

```powershell
# 1) 生成 21 类：20 类硬链接 + 其它中餐桶；另留 29 类做「没见过的清单外」测试
.\.venv\Scripts\python.exe scripts/prepare_cn241_other.py
# 2) 训练（约 45 分钟）
.\.venv\Scripts\python.exe scripts/train_cn241.py --mode finetune --data-root data/splits/cn241_21 --classes results/tables/cn241_21_classes.json --init results/runs/resnet18_last_stage_aug_f101n/best.pt --epochs 8 --batch-size 64 --workers 4 --out results/tables/cn241_21.json --save-dir results/runs/cn241_21
# 3) 五集评估与规则搜索
.\.venv\Scripts\python.exe scripts/eval_cn_other.py
.\.venv\Scripts\python.exe scripts/search_cn_other_rule.py
```

#### 5.7.2 先问「这是不是食堂菜」：域判别头

> 同上：本节是**第一版主干**上的域头；241 类预训练主干上重拟合的版本见 5.7.3，现行版本（22 类主干、阈值 0.2868、AUC 0.9831）见 5.7.9 ③。

上一版把真实西餐照的误接受从 44% 压到 21%，剩下的全是「看起来像某道菜」的：一盘鸡翅被塞进可乐鸡翅，一块蛋糕被当成糖醋里脊。桶救不了它们——桶里装的是**别的中餐**，而披萨根本不是中餐。21 个类全是中餐，「别的菜系」没有出口。

**不训第二个网络。** 主干在倒数第二层已经输出 512 维池化特征，同一个前向就能拿到；在它上面拟合一个逻辑回归（标准化 + `class_weight="balanced"`，C 从 0.003 扫到 3 按验证 AUC 选，选中 0.1），回答「这张像不像食堂中餐」。产物是一个 10 KB 的 JSON（512 个权重 + 均值/方差 + 一个阈值），推理只多一次点积——没有第二个模型、没有第二次前向，8 GB 卡上零成本。门控用的三个视角特征取平均后过分类器。

**训练数据。** 正例 `data/splits/cn241_21/train`（12,000 张 21 类中餐），负例 `data/splits/train`（12,000 张 Food-101 西餐）；验证 2,214 / 2,000，测试 3,858 / 5,000。`scripts/extract_domain_features.py --views 1` 先把 37,550 张图的特征抽出来存 `results/tables/domain_feats.npz`（单视图 84 张/秒，约 8 分钟；平均池化 hook，不额外写任何图片），`scripts/fit_domain_head.py` 再拟合。

**阈值。** 取中文验证集分数的 5% 分位（0.2554）——和 0.32 / 0.18 / 0.3445 用的是同一个误报预算，不是拍脑袋。验证集 AUC 0.974；这个阈值上验证集保留 95.0% 的中餐、拒掉 85.1% 的西餐。单独看这个头（不含门控 / 桶 / 否决）：21 类测试集 91.3% 被判「是食堂菜」，Food-101 测试集只有 14.4%，100 张真实食堂照 34.0%。

**接进决策链之后。** 它是纯否决：`p_domain < 0.2554` 直接判「不是食堂菜」，与其它几道闸并列：

| 规则 | 清单内（2,462） | 清单外中餐（360） | 没见过的中餐（232） | 非中餐（808） | 真实西餐照（100） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 21 类（上一版） | 91.3% | 24.2% | 32.3% | 20.4% | 21.0% |
| **21 类 + 域判别**（上线） | **89.6%** | **20.8%** | **31.5%** | **9.7%** | **13.0%** |

代价是清单内又让掉 1.7 个百分点（94.4 → 91.3 → 89.6，两版合计 4.8 pt），换来非中餐的误接受腰斩、真实西餐照 21% → 13%。第四、五列几乎不动不是巧合：域头判的是**菜系**，不是「认不认识」，清单外中餐仍要靠桶（5.7.1），两者互补。

**分菜看真实照。** 披萨 11 张、汉堡 12 张、巧克力蛋糕 8 张、薯条 7 张、热狗、冰淇淋、千层面、松饼、华夫饼全部 0 接受；剩下的主要是鸡翅 75%（8 张里 6 张仍进）和饺子 30%——鸡翅和可乐鸡翅 / 糖醋里脊在 512 维上确实像，饺子则落在桶和包子的边界上（见 5.7.1）。

**阈值敏感度**（`scripts/pick_domain_threshold.py` 用落盘的每张分数重扫，不用再跑前向）：

| 域头阈值 | 清单内 | 非中餐 808 | 真实西餐 100 |
| ---: | ---: | ---: | ---: |
| 0.05 | 91.0% | 15.0% | 18.0% |
| 0.10 | 90.7% | 12.8% | 15.0% |
| **0.2554**（上线） | **89.6%** | **9.7%** | **13.0%** |
| 0.40 | 87.7% | 7.9% | 11.0% |
| 0.60 | 85.0% | 5.8% | 8.0% |

往右调很诱人，但清单内每让出 1 个百分点，非中餐只再少 0.6 pt 左右——5% 分位恰好在这条曲线开始变缓的地方，所以没有为几个点去牺牲清单内。

**已知局限。** ① 训练时没见过的中餐（`cn241_21_ood` 的 29 类）单独过域头只有 79.7% 被判成中餐——它们是中餐但不在训练分布里，域头会误伤约两成；完整决策链里这组只从 32.3% 掉到 31.5%，因为桶和门控已经先拦住了大部分。② 特征来自当前 21 路主干，**换主干重训要重抽特征、重拟合**。③ 鸡翅这类在 512 维上和中式鸡翅菜重合，域头无能为力。

**复现。**

```powershell
# 1) 抽特征（单视图，约 8 分钟）→ results/tables/domain_feats.npz
.\.venv\Scripts\python.exe scripts/extract_domain_features.py --views 1
# 2) 拟合 + 选 C + 5% 分位阈值 → results/tables/domain_head.json（10 KB）与指标
.\.venv\Scripts\python.exe scripts/fit_domain_head.py --mode mean
# 3) 完整决策链评估（5 集，约 9 分钟）与阈值敏感度
.\.venv\Scripts\python.exe scripts/eval_domain_gate.py
.\.venv\Scripts\python.exe scripts/pick_domain_threshold.py
```

#### 5.7.3 换主干：241 类预训练（21 类，已被 5.7.9 取代）

5.7.1 的代价里最刺眼的一条是白斩鸡 76.5% → 58.8%：21 路从 Food-101N 主干热启动，主干从没见过大多数中餐，分类头只能靠 12,000 张图现学。把 CNFOOD-241 的全部 241 类先学一遍，再回到 21 路，是更直接的修法。

**预训练。** `scripts/prepare_cn241_all.py` 把 train600x600.zip 按 90/10 切成 train 153,746 / val 17,122，val600x600.zip 原样当 test 20,943（与 5.7 同一协议，21 路测试集不在其中）。5 epoch、从 `resnet18_last_stage_aug_f101n/best.pt` 热启动、分类头重初始化，8 GB 卡上 783–874 s/epoch，整轮约 2 小时 32 分。验证 70.94%，test Top-1 **69.27%** / Top-5 91.54% / ECE 2.56%，`T = 0.822`（241 类、每类约 700 张，这个数已经够当主干用；见 `results/tables/cn241_all_pretrain.json`）。

**回到 21 路。** 同一个 `train_cn241.py --mode finetune`，只把 `--init` 换成 `cn241_all_pre/best.pt`；8 epoch，best epoch 7，验证 87.08% / macro-F1 88.45%，test Top-1 **79.83%** / Top-5 97.64% / ECE 5.11%，`T = 0.778`——比第一版的 75.40% 高 4.43 pt，也高于 20 类模型 87.73% 在 21 路上的应有水平。

**弱类回来了。** 白斩鸡 77.1%（第一版 58.8%）、木须肉 83.5%、糖醋排骨 71.0%（64.1%）、青椒肉丝 72.5%（70.2%）、农家小炒肉 76.3%；桶自己的召回 66.5%（第一版 59.2%）。仍在 70% 附近的是番茄炒蛋一类「本来就靠颜色/形态混」的菜，不是结构性缺陷。

**门控与域头都要重测。** 门控仍是 5.7.1 那条扣桶质量的最差视图规则，但分数分布变了：验证集清单内 5% 分位从 0.3445 移到 **0.4088**（另两种规则 rob21 / rob20 分别是 0.4008 / 0.2626，见 `scripts/search_cn_other_rule.py` 与 `results/_search_pre.log`）。域判别头按 5.7.2 的方法在**新主干**上重抽特征、重拟合（`results/tables/domain_feats_pre.npz`，37,550 条）：C=0.1，阈值 0.3524，验证 AUC **0.9857**（第一版 0.974），该阈值保留 95.0% 中餐、拒掉 92.6% 西餐；单头 cn_te 90.4% / f101_te **6.8%**（第一版 14.4%）/ 真实食堂照 30.0% / 负样本 29.0%。

**完整决策链**（`scripts/eval_domain_gate.py`，五个集合同 5.7.2）：

| 规则 | 清单内（2,462） | 清单外中餐（360） | 没见过的中餐（232） | 非中餐（808） | 真实西餐照（100） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 第一版 21 类 + 域判别 | 89.6% | 20.8% | 31.5% | 9.7% | 13.0% |
| 241 预训练 21 类 + 新域头 | 88.9% | 16.1% | 22.8% | 5.1% | 12.0% |
| **+ 可信域头放宽 0.90→0.36**（上线） | **90.3%** | **16.1%** | **23.7%** | **5.2%** | **13.0%** |

清单内再让 0.7 pt，换清单外中餐 −4.7 pt、没见过的中餐 −8.7 pt、非中餐 −4.6 pt、真实西餐照 −1.0 pt；而被接受的清单内照片 Top-1 高了 4.4 pt——**同样的「不在清单里」误报率下，答对的比例明显更高**。分菜看，饺子 8.3% → 8.3%、汤包 41.7% → 33.3%、糖醋里脊 87.5% → 83.3%、回锅肉 79.2% → 75.0%，仍是「长得太像」那几组（5.7.1 末尾）；清单外中餐整体从 24.2% 降到 16.1%。

**可信域头放宽门控。** 这 0.7 pt 里大半是域头误伤：域头给到 ≥ 0.90 时，它几乎不可能把西餐看成食堂菜，这时把门控阈值从 0.4088 放宽到 0.36（`FOODCLS_CN_TRUST=0.90:0.36`，设 `0` 关闭；`src/foodcls/app.py` 的 `scope_of` 在扣桶 robust 之后 `threshold = min(threshold, 0.36)`，桶 / 清单外 / veto 三道闸不受影响）。阈值只在验证集上定（cn241_full/val，1,864 张），test 报数：清单内 88.9 → **90.3%**（val 90.8 → 92.0%），代价是没见过的中餐 22.8 → 23.7%、真实西餐照 12.0 → 13.0%，清单外中餐与桶不变；被接受的清单内照片 Top-1 93.8 → 93.3%（新增的 36 张里约六成答对，所以平均略降）。旧数字留在 `results/tables/domain_gate_pre_backup.json`。

**外部测试集只够测一道菜。** Kaggle 的 16 道名菜（`data/external/16chinese`，test/val 各约 580 张）与 20 道食堂菜只有**糖醋里脊**同名同菜（小笼包≠包子、东坡肉≠红烧肉），原计划「用交集类做外部验证」折成一道菜：先用 md5 + dHash（8×8，汉明 ≤ 4）对 cn241_21 的 21,031 张训练/验证图去重，398 张候选里 6 张近似重复、0 张 md5 相同，剩 **392 张**跑完整决策链——Top-1 **88.52%**、接受率 **92.09%**、被接受照片 Top-1 **90.58%**（test 37 张 94.6% / val 41 张 82.9% / train 314 张 88.5%）。跨数据集没崩，但一道菜代表不了整体；真正的对外数字要等新增拍摄或 ChineseFoodNet（208 类、18.6 万张，需登录）。脚本 `scripts/eval_external_cn.py`，结果 `results/tables/cn_external.json`。

**复现。**

```powershell
# 1) 241 类语料（约 1 分钟，硬链接）
.\.venv\Scripts\python.exe scripts/prepare_cn241_all.py
# 2) 预训练（约 2.5 小时）
.\.venv\Scripts\python.exe scripts/train_cn241.py --mode finetune --data-root data/splits/cn241_all --classes results/tables/cn241_all_classes.json --init results/runs/resnet18_last_stage_aug_f101n/best.pt --epochs 5 --batch-size 64 --workers 4 --out results/tables/cn241_all_pretrain.json --save-dir results/runs/cn241_all_pre
# 3) 21 路微调（约 35 分钟）
.\.venv\Scripts\python.exe scripts/train_cn241.py --mode finetune --data-root data/splits/cn241_21 --classes results/tables/cn241_21_classes.json --init results/runs/cn241_all_pre/best.pt --epochs 8 --batch-size 64 --workers 4 --out results/tables/cn241_21_pre.json --save-dir results/runs/cn241_21_pre
# 4) 门控扫阈值、重抽域头特征并重拟合、五集决策链
.\.venv\Scripts\python.exe scripts/search_cn_other_rule.py
.\.venv\Scripts\python.exe scripts/extract_domain_features.py --views 1
.\.venv\Scripts\python.exe scripts/fit_domain_head.py --mode mean
.\.venv\Scripts\python.exe scripts/eval_domain_gate.py
```

**踩过的坑。** ① 21 路训练第 5 个 epoch 记了 36,412 s，是机器在 00:18 进入 Modern Standby、10:02 才唤醒，墙钟被算进了 epoch 计时；真实算力没变（其余 epoch 228–411 s），重训前先看电源/睡眠设置。② 241 类预训练第 5 个 epoch 也异常到 1723 s（其余 783–874 s），原因未定，重跑时留意后台扫描/页文件。③ **换主干必须重抽域头特征并重拟合**（5.7.2 局限②），否则域头判的是旧主干的空间。④ 打包脚本里食堂 run 目录、门控阈值、域头 JSON 三处要一起改，漏一处就是「新权重配旧阈值」。⑤ PowerShell 5.1 的 `>` 与 `Tee-Object` 写 **UTF-16LE**，日志直接用 read 工具会报 binary file——重定向改用 `| Out-File -Encoding utf8`，存量日志用 `scripts/fix_log_encoding.py` 一次转成 UTF-8。
#### 5.7.4 强增广 A/B（否）

`build_transforms` 现在接受 crop_scale / jitter / hue / gray_p，`train_cn241.py --aug strong` 是食堂配方：裁剪下限 0.45、亮度/对比度/饱和度 0.5、色相 0.08、10% 灰度——假设是白斩鸡这类浅色菜吃亏在拍照光线下，强增广应该把差距补回来。同 init、同种子重训 8 epoch：

| 版本 | val | test top-1 | top-5 | ECE | 白斩鸡 | 木须肉 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 基线（上线） | 87.08 | 79.83 | 97.64 | 5.11 | 82.4 | 90.7 |
| 强增广 | 87.13 | 79.86 | **98.37** | 5.64 | 79.4 | 86.6 |

**结论是否。** 总 top-1 只多 0.03 pt（噪声级），val 持平，top-5 多 0.73；但白斩鸡反而 −3.0、木须肉 −4.1，糖醋里脊 +3.0、青椒肉丝 +2.3、手撕包菜 +2.3，几项互相抵消。所以瓶颈不是拍照的色温/亮度，而是这些菜的类内差异（切法、配菜、酱色深浅）——要再往上得动数据或标签，增广这条路到此为止。权重留在 `results/runs/cn241_21_strong`，未上线。

复现：`python scripts/train_cn241.py --mode finetune --data-root data/splits/cn241_21 --classes results/tables/cn241_21_classes.json --init results/runs/cn241_all_pre/best.pt --epochs 8 --batch-size 64 --workers 4 --aug strong --out results/tables/cn241_21_strong.json --save-dir results/runs/cn241_21_strong`

#### 5.7.5 拒识之后：一个按钮把照片送去对的标签

五个模式各有一套清单，被一个模式拒掉的照片常常属于另一个：食堂标签里拍了一盘披萨，单菜标签里拍了一碗红烧肉。以前只能在四个带清单的标签之间手动试；现在拒识卡片下面多一个按钮「换到「单菜识别」再试一次」，点了就用同一张图在目标标签上重跑一次。按钮只在**真实上传**时出现（样例图库按标签分开，跨标签取不到那张图）。

**只在目标标签自己也会接受时才给按钮。** 服务端不是拿当前的头再猜一次，而是把完整的判定链——自己的头、自己的门控、自己的桶、自己的 veto——在目标标签上跑一遍，`suggest_tab()` 只在目标标签的 `in_scope` 为真时返回按钮，所以按钮点下去不会再被拒一次。清单顺序是 食堂→(单菜, 116 类)、单菜→食堂、116 类→食堂；「混合餐盘」与「分格托盘」不参与，它们是纠错工具不是分类器。画面里没菜、包装照这两类拒识也不给按钮——问题出在照片，不在标签。

**三套门控收口。** 三个标签原来各写一份名字、阈值、拒识文案，`_SCOPE_SPECS` 现在是一张表（`names / zh / threshold / label / tab / examples`），`scope_of()` 只查表，判定逻辑一行没动；`/api/predict`、`/api/wide/predict`、`/api/cn/predict` 仍然各走各的阈值（0.32 / 0.18 / 0.4088，食堂另有可信域头放宽 0.36）。

**实测**（`scripts/eval_tab_route.py`，每个图集随机抽 100–150 张，写 `results/tables/tab_route.json`）：

| 起点 | 评估集 | 被拒 | 给了按钮 | 按钮后答对 |
| --- | --- | ---: | ---: | ---: |
| 食堂标签 | 真实食堂照（100，全西餐） | 87 | 84 | **79（94%）** |
| 食堂标签 | 清单内 val（150） | 9 | 4 | 0 |
| 食堂标签 | 清单内 test（150） | 9 | 6 | 0 |
| 单菜标签 | 清单内 val（150） | 38 | 36 | **35（97%）** |
| 单菜标签 | 清单内 test（150） | 50 | 50 | **47（94%）** |

两头的结论不一样：**单菜→食堂**很干净，清单内照片被单菜标签拒掉后几乎都能在食堂标签答对（94–97%），外部集 0 误切；**食堂→单菜**对西餐有效（94%），但对清单内照片是个陷阱——那 10 张给按钮的照片全部答错，因为食堂标签拒它们的原因恰恰是"这张太像食堂菜、但认不出是哪道"。

**为什么不用域概率做开关（否）。** 直觉是"域头说不是中餐，就换到西餐标签"，实测分不开：被食堂标签拒掉的 9 张 val 照片，域概率中位数 0.859；9 张 test 照片中位数 0.299；而 87 张真实西餐照里中位数只有 0.052——三组叠在一起，任何 domain 阈值不是漏西餐就是误切食堂照（t=0.10 时 val 0/9、real 53/87）。真正有用的信号是**食堂标签为什么拒**：`veto`（认出了清单外中餐）和 `weak`（什么都没认出）说明这张本来就是食堂菜，只是难拍，换台只会把木须肉答成汉堡，所以这两类不给按钮；`domain`（域头说不是中餐）和 `other`（桶说不在 20 道里）才换台。这一步把清单内的误给按钮从 12 张降到 10 张（val 8→4、test 9→6），代价是西餐给按钮少 1 张（85→84）。

**代价。** 按钮不是白给：拒识时服务端多跑一次目标标签的完整判定（单次 verdict：single 34 ms、wide 67 ms、cn 68 ms，均值；最差 320 ms），这段耗时加在**每次拒识**上，不只是点按钮时。外部集的"答对"列按类名相等统计，跨清单的类名不同，所以外部集那几列不适用，看 real 与清单内两列即可。

复现：`python scripts/eval_tab_route.py`（约 50 秒，CPU 也行）。

#### 5.7.6 类平衡与 focal：A/B（否，但把瓶颈看清了）

食堂头最弱的是样本少的类：`boiled_chicken` 训练集只有 223 张，多数类 842 张。这一轮不动其它超参，只换损失：反频率类权重（clip 到 [1/4, 4]，记 `bal`）、在此基础上再加 focal γ=1（`focal`）、以及把兜底类 `other_cn` 钉回权重 1.0 的版本（`bal_noother`）。三次都是 8 epoch、同一初始化 `results/runs/cn241_all_pre/best.pt`、同一 batch/seed，只有损失不同。

| 变体 | val top-1（best ep） | test top-1 | 20 道菜 top-1 | other_cn | top-5 | ECE | 宏平均 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 基线 `cn241_21_pre` | **87.08**（7） | **79.83** | 87.41 | 66.5 | 97.64 | 5.11 | 86.3 |
| `bal`（权重） | 86.63（8） | 77.66 | **89.24** | 57.2 | 96.35 | 5.88 | **88.0** |
| `focal`（权重 + γ=1） | 86.22（7） | 79.78 | 87.86 | 65.5 | **98.65** | **4.72** | 87.0 |
| `bal_noother`（other_cn 不加权） | 86.99（8） | 79.78 | 88.02 | 65.3 | 97.17 | 4.97 | 87.1 |

test 的 3,858 张里有 1,396 张是 `other_cn`（「别的中餐」兜底类），2,462 张是那 20 道菜；网页真正要分的只有这 20 道，所以单独列一栏。

- **类权重把菜认准了，把「不是这些菜」认废了**：20 道菜 +1.83（`boiled_chicken` 82.4→94.1、`sweet_sour_ribs` 71.0→77.9、`sweet_sour_pork` 87.8→93.1），宏平均 +1.7，但 `other_cn` 掉 9.2，总 top-1 −2.18。兜底类占 test 的 36%，一掉就把菜的收益全吃掉。
- **把兜底类钉回 1.0 之后两头都不赚**：`other_cn` 回到 65.3（−1.2），菜的增益缩到 +0.61，总 top-1 −0.05——等于白跑一轮。原因是权衡不在权重本身，而在 `other_cn` 与 20 道菜的决策边界：加权只是把边界推过去，推回来就回到原点。
- **focal 换来的是校准不是准确率**：top-1 持平（−0.05）、top-5 +1.01、ECE −0.38，但 val 掉 0.86、宏平均 −0.7。既然网页展示 top-3、且域头/threshold 都是在 val 上定的，val 掉就不值得换。
- **三条都不上线**，当时那版（21 类）权重是 `cn241_21_pre`；现在部署的是 5.7.9 的 22 类头 `cn241_22_pre`，损失配方没变。共同结论：**瓶颈不在损失函数**，而在类内差异（切法、配菜、酱色——见 §5.7.4 的强增广 A/B 同样无效）和数据边界（`other_cn` 与 20 道菜的界线本身模糊，见 §5.7.1）。要真提升只能补真实托盘照片（HANDOFF 待办 1）。

复现（三次只差后三个参数）：

```powershell
$env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
$env:PYTHONPATH="E:\项目作业\.venv\Lib\site-packages"   # 见下面踩坑 ①
.\.venv\Scripts\python.exe scripts/train_cn241.py --mode finetune --data-root data/splits/cn241_21 --classes results/tables/cn241_21_classes.json --init results/runs/cn241_all_pre/best.pt --epochs 8 --batch-size 64 --workers 4 --eval-workers 4 --class-balance weights --balance-cap 4 --out results/tables/cn241_21_bal.json --save-dir results/runs/cn241_21_bal
# focal：再加 --focal-gamma 1.0；bal_noother：再加 --balance-skip other_cn
```

踩坑（这几轮真正花时间的地方，也是「为什么慢」的答案）：

1. **Windows 下 DataLoader 的 worker 用 base 解释器启动**。`multiprocessing` 在 spawn 模式下取 `sys._base_executable`，venv 的 base 是 `E:\Python\python.exe`（另一份 **CPU-only** 的 torch）；子进程于是 import 到错误的 torch，管线**静默死锁**——父进程等 data、worker 占 0% CPU、不报任何错、不打印任何 epoch。用 `PYTHONPATH` 指向 venv 的 `site-packages` 让子进程加载同一份 torch 才解决（两个解释器同为 Python 3.13.12，ABI 一致）。
2. **torch 默认 24 个 intra-op 线程空转**。默认设置下进程 10 s 烧 206 CPU 秒（≈20 核），GPU 只有 0–9%；在 worker 里再开 4 线程对 224² 小张量是负收益。`OMP_NUM_THREADS=1` + `MKL_NUM_THREADS=1` + `--workers 4` 实测 **124 张/s**，单进程只有 51 张/s（8.1 vs 19.6 ms/张）。
3. 本文档早先的复现命令写 `--workers 4`，照着跑会慢 2.4 倍——已全部改成 `--workers 4`。
4. 本机电源方案是 OEM 的 **Silent**（CPU 固定 2.2 GHz 无 turbo、GPU 在 P4、功率上限 100 W），所以 epoch 337–438 s 是正常值；之前 `cn241_21_pre` 那轮 228–411 s 同量级，别把「机器降频」误判成代码退化。

#### 5.7.7 自己筛一套对外测试集：`scripts/ingest_web.py`

前面的外部集只有一道菜（16chinese 的糖醋里脊 392 张，88.5%），报告里最缺的一栏是「20 道菜整体对外多少」。补这一栏只能自己收图，而收图真正难的不是下载，是**判断哪些图能算「外部」**：九宫格拼图、带水印的菜单图、自己 test 集里的同一张照片，混进去一张，报出去的准确率就是假的。工具把这一步做成可复现的流程，人只负责最后看一眼。

按菜名把图丢进 `data/external/web20/inbox/<slug>/`（slug 与 `data/splits/cn241_21/train` 的目录名一致，`other_cn` 也可以，用来收困难负样本），然后三条命令：

```powershell
.\.venv\Scripts\python.exe scripts/ingest_web.py scan --fresh   # 体检 + 去重 + 出联系表
.\.venv\Scripts\python.exe scripts/ingest_web.py apply           # 按 review.csv 的判定写 accepted/
.\.venv\Scripts\python.exe scripts/ingest_web.py status          # 每道菜还差几张
```

`scan` 直接判死的四类（写进 `review.csv` 的 `verdict`，不再浪费人的时间）：分辨率短边 < 400、长宽比 > 2.6 或 < 0.38（截图/全景）、动图、以及**三层去重**——本批内 md5 相同、本批内 dHash 汉明距离 ≤ 4（同一张图换尺寸/重压）、与 `results/tables/_fingerprint_cn241_21.json` 里任何一张距离 ≤ 4。指纹现在覆盖 **24,889 张**（train 18,817 + val 2,214 + test 3,858），补 test 是这一轮专门做的：外部集若撞上自己的 test，等于拿测试集给自己打分。目录名写错或缺类名同样判死（`reject:unknown_class` / `reject:no_class`）——没标签的图收进来只是垃圾。

`scan` 只标记、不判死的三类，写进 `flags` 供人眼判断：`collage`（检测窄幅纯色接缝 + 贯穿全图的强边，九宫格最容易漏的就是这种）、`frame`（外圈 ≥ 3/4 是纯白/纯黑边，截图和菜单卡）、`blurry`（拉普拉斯方差 < 40）。每道菜每 96 张拼成一张带编号的联系表 `review/sheets/<slug>_01.png`，编号与 `review.csv` 的 `idx` 一一对应——看图上第 12 号不对，就在表里把 12 行改成 `reject`。

`apply` 只认 `verdict` 以 `k` 开头的行：重编码成 JPEG（长边 ≤ 1600、`optimize`、渐进式）并**剥掉 EXIF**（相机型号、GPS 对模型没用，却会让不同机器上的读图行为不一致），写 `accepted/<slug>/`；被拒的**移动**到 `rejected/<slug>/` 而不是删除——当初为什么扔掉它，下一批还会遇到同类问题。同时写 `manifest.csv`（md5、原始尺寸、来源 URL），报告里要交代「这 N 张是 2026-11 从公开图库筛的」时用得上。若在 `inbox/<slug>/` 放一个 `sources.csv`（列 `file,url`），URL 会自动进 manifest。

两条纪律，工具管不了、只能靠人：

1. **筛测试集的标准只能是「这是不是一张真实的、非摆拍、非修图的家常菜照片」，不能是「我认不认得这道菜」。** 认不出的那张恰恰最该留——模型的错误正好发生在人也不确定的地方。要严筛的是训练补充，不是测试集。
2. **测试集一次定死。** 报出数字之后再往里加图、删图，就是在测试集上调参，这一栏也就没意义了。要扩就新开一套（`--out data/external/web20_v2`），两套都报。

网图只放 `data/external/`（已被 `.gitignore` 的 `data/*` 挡住），**不进 `dist/FoodDemo.zip`**——分发包是要给别人跑的，不能带来源不明的图片。

工具本身有 8 个测试（`tests/test_ingest_web.py`）：dHash 在半尺寸重压下仍 ≤ 4 位差异、拉普拉斯能分开清晰与模糊、拼贴检测在 2×2 网格上触发而在单张照片上不触发、白边卡片 `frame_frac` ≥ 0.75、汉明距离与空指纹的边界、`scan` 把重复/过小/极端长宽比/缺类名分别判成不同 `reject:` 前缀、`apply` 输出无 EXIF 的 JPEG 且把拒收项移走、空目录返回 2。

#### 5.7.8 20 道菜的整体对外数字：623 张网图，95.7%

上一节只有工具，没有数字。这一轮把图收齐了，报告里那栏空着的位置可以填了。

**收图。** `scripts/fetch_web.py` 用 Bing 图片搜索当索引（`cn.bing.com/images/async` 分页，每页 35 条，3 页 ≈ 100 个候选），20 道菜各 45 张，8 线程下载、按提交顺序回放保证编号确定：**817 张，370 s**。查询模板只有一个 `{zh}`，试过加「食堂 快餐」这类语境词，Bing 会返回握手照和商务会议图——**查询只能用菜名本身**。

**筛。** `ingest_web.py scan` 判死 87 张（过小 54、与本批或 CNFOOD-241 重复 33），剩 730 张进 `accepted/`。然后人工过 38 张逐类联系表（`review/sheets/_cls_<slug>_<page>.png`，每格标文件名和模型 top），按两条规则再删 107 张：

- **删**「模型判成别的菜、我目视也确认是别的菜」的图（我自己标错的：糖醋排骨那批里大半是无骨里脊、包子那批混了烧麦和小笼、水煮肉片里混了蒜泥白肉和毛血旺）；
- **删**非成品菜照片：九宫格拼贴 26 张（机械判定）、大字水印/步骤图/卡通线稿/白底产品图、只有番茄没蛋的「番茄炒蛋」。

**留**「模型判错、但图上确实是该类」的图——这些才是模型真错，必须计入。

剩 **623 张**（每类 15–43 张），逐张过 `scripts/eval_web20.py`（完整判定链：域头 + other 头 + veto + 弱门）：

| 指标 | 数值 |
|---|---|
| 20 道菜整体 top-1 | **95.67%**（596/623） |
| 接受率 | **84.43%** |
| 被接受图的 top-1 | **96.77%** |

逐类最弱的是 braised_chicken 75.0%（n=32）、braised_pork 84.6%（n=39）、mu_xi_pork 89.5%（n=38）、sweet_sour_pork 92.1%（n=38）；其余 16 类 94.7%–100%。**接受率**最差的是 baozi 31.6%（19 张只放行 6 张）、boiled_chicken 61.5%、fried_noodles 72.1%、cola_wings 76.2%、braised_pork 76.9%。

**误拒来自哪。** 623 张里 537 接受、47 域头、25 other 头、14 弱门。域头仍是最大误拒源，且集中在包子（19 张里 9 张被判「不是中餐菜」）和白斩鸡、炒面、可乐鸡翅——这四类的 `p_domain` 均值只有 0.44/0.65/0.71/0.69，其余 16 类都在 0.85 以上。去掉域头的反事实：接受率 84.4% → 90.2%，top-1 不变。域头在内部五集上是净赚的（§5.7.3），在网图上却是净亏的——**因为网图是浅景深棚拍特写，域头学到的是「食堂托盘/深色桌布」这个场景**，不是菜本身。

**27 张错在哪。** 一半以上是红烧类互相串：braised_pork → sweet_sour_ribs 6 张、braised_chicken → sweet_sour_ribs 4 张（重糖色 + 小块肉，和糖醋排骨视觉上确实接近）；其次是黄焖鸡 → 农家小炒肉 3 张、木须肉 → 炒面/小炒肉 4 张。

**这个数字不能直接和内部 test 比。** 内部 test 的 79.83% 里有 1,396 张是 `other_cn` 兜底类（占 36%）；只算 20 道菜是 87.41%。即便如此，外部 95.67% 仍高于内部 87.41%，原因是网图全是**单菜特写、主体占满画面、光线干净**，而内部 test 是食堂实拍——同一模型在两个域上的差距，恰好量化了「摆拍 vs 托盘」这件事本身有多难，也就是 §5.7.5 那 44.0% 托盘 F1 的另一种说法。

复现：

```powershell
.\.venv\Scripts\python.exe scripts/fetch_web.py --per-dish 45 --pages 3   # 收图
.\.venv\Scripts\python.exe scripts/ingest_web.py scan --fresh              # 体检 + 联系表
# 人工改 review.csv 的 verdict，再 apply；人工判定另存 results/tables/web20_review.json
.\.venv\Scripts\python.exe scripts/ingest_web.py apply
.\.venv\Scripts\python.exe scripts/eval_web20.py                          # -> results/tables/cn_web20.json
```

图片本身不进 git（`.gitignore` 的 `data/*` 挡住），入库的是**冻结清单** `results/tables/web20_manifest.csv`（623 行：文件名、标签、模型 top、是否接受、两个头概率）和 `results/tables/web20_review.json`（每一张被删的理由）。清单里的顺序和内容此后不再改——这就是这一栏的可复现边界。

### 5.7.9 部署侧收尾：五模型集成、米饭拆成第 22 类、域头重拟合（现行上线）

5.7.3 之后又做了一轮「不用新数据也能改」的收尾，六项全部上线，另外三项是只报不改的诊断。

**① 五模型集成（现行上线）。** 五个同架构（resnet18 / 20 类）但训练配方不同的 run——`resnet18_last_stage_aug`（无外部数据）、`resnet18_last_stage_aug_f101n`（部署主干）、`..._f101n_nodedup`、`..._f101n_e24`、`..._seed7`——把六视图的 logits 逐视图平均后再 softmax，温度在验证集 2,000 张上重新拟合（`scripts/fit_ensemble_temperature.py`，网格 0.30–2.50，NLL 最小）：**T = 0.63**，写 `results/tables/ensemble_calibration.json`。

| 数据 | 单模型 E7（T=0.736） | 五模型集成（T=0.63） |
| --- | ---: | ---: |
| Food-101 val（2,000） | 88.20% / ECE 12.6% | **89.95% / 1.44%** |
| Food-101 test（5,000） | 93.40% | **94.40% / 1.52%** |
| 代理食堂域（1,000） | 73.00% | **76.10% / 2.63%** |
| 代理食堂域·重抽种子（1,000） | 70.00% | **73.50% / 4.35%** |

门控阈值仍是 0.32、仍是前三视图 worst-view，**门控只读 0 号成员（f101n）的特征**，因为 `foodgate.json` / `packaging.json` 是在它的 512 维池化特征上拟合的（见 §4 的主干绑定）；集成只负责排序。代价是推理从 4.5 ms 涨到 18.7 ms（RTX 4060 Laptop，六视图），对网页无感；分发包从 169 MB 涨到 327.6 MB（多四个 42.7 MB 的 `best.pt`，解包 369.9 MB）；第二十五轮重打包（换成 41 类 tray 头 + 托盘示例图）后是 330.1 MB / 292 项、解包约 355.4 MB。`FOODCLS_ENSEMBLE=0` 或 `scripts/start_demo.ps1 -NoEnsemble` 可退回单模型，`/api/health` 的 `ensemble` 块会报成员数、run 名和温度。

**② 米饭拆成第 22 类。** 之前米饭被并进「其它中餐」桶，托盘里一碗米饭只能算「不是这 20 道」。现在把 CNFOOD-241 第 172 类（train 811 / val 90 / test 66）拆出来当独立类，得到 **20 道菜 + 米饭 + 其它中餐 = 22 类**（`data/splits/cn241_22`，`results/tables/cn241_22_classes.json`；`scripts/prepare_cn241_rice.py`）。桶按同一套 pool / CAP / 种子重建，只跳过 172：桶 2,100 → 2,088（train）、350 → 348（val）、1,396 → 1,388（test）。

从 `cn241_all_pre/best.pt` 微调 8 epoch，best epoch 7，验证 87.53%：**test Top-1 80.54% / Top-5 98.06% / ECE 5.44%，T = 0.774**（21 类：79.83 / 97.64 / 5.11）。米饭这一类 87.88%，桶 68.30%（21 类 66.48%）。20 道菜的宏平均从 87.28% 掉到 86.97%（−0.31 pt）——涨的是糖醋里脊 87.8 → 92.4、青椒肉丝 72.5 → 77.1、手撕包菜 89.3 → 92.4、黄焖鸡 77.1 → 80.2、红烧肉 86.3 → 89.3，跌的是辣子鸡 87.0 → 82.4、鸡蛋羹 93.1 → 89.3、炒面 93.1 → 90.1、包子 92.4 → 89.3、炒青菜 84.3 → 81.4。

五集完整决策链（`scripts/eval_cn_other.py`，`results/tables/cn_other_22.json`；训练集/测试集都换成 cn241_22）：

| 规则 | 清单内（2,528） | 清单外中餐（360） | 没见过的中餐（232） | 非中餐（808） | 真实西餐照（100） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 21 类（5.7.3 上线） | 90.33% | 16.11% | 23.71% | 5.20% | 13.00% |
| **22 类 + 新域头（现行）** | **90.43%** | 20.56% | 25.00% | 6.81% | 10.00% |

清单内多 0.1 pt、真实西餐照再降 3 pt（域头更强了），代价是清单外中餐 +4.5 pt、非中餐 +1.6 pt——新主干把「像食堂菜」的可疑图也拉高了一点，这是拆米饭换来的一点点松。门控阈值沿用 **0.4088**（22 类在验证集上的 5% 分位是 0.4064，几乎相同，不再改常量），域头阈值换成下面重拟合的 0.2868。

**③ 域头必须跟着重拟合。** 换主干后旧头的判别力从 AUC 0.9831 掉到 0.9513（西餐分数均值从 0.10 抬到 0.25），所以按 5.7.2 的老流程在 22 类骨干上重抽特征（`results/tables/domain_feats_22.npz`，37,696 张）与重拟合：**C = 0.03，阈值 0.2868，验证 AUC 0.9831，保留 95.0% 中餐、拒掉 90.25% 西餐**（旧头 C=0.1 / 0.2554 / AUC 0.9737 / 0.851）。各集接受率：cn_te 91.1%（旧 91.3）、cn_va 95.0%、f101_te **9.7%**（旧 14.4%）、真实食堂照 28.0%（旧 34.0）、负样本 22.5%（旧 31.2）。旧头留在 `results/_domain_head_21class.json`。

**④ 逐类阈值的一处错位（已修）。** `scripts/eval_mixed_plate.py` 原来把 40 类概率整体传给只该看后 20 类的 `per_class_thresholds`，食堂那 20 类的阈值会落错位置，白丢 0.17–0.37 F1。修成两段切片后：西餐逐类 F1 **53.97 → 54.14**、食堂 **56.07 → 56.44**，整盘完全正确 11.0 / 12.0。全局阈值那一行不受影响，仍是 53.17 / 55.89。

**⑤ 素材退化曲线（只报不改）。** 用 `data.py` 的 `degrade_canteen_image(..., strength=s)`（s 从 0 到 1 线性缩放旋转、裁剪、透视、色偏、模糊、暗角、噪声与 JPEG 质量，随机数抽取顺序与 s 无关）把 22 类 test 每类抽 20 张逐档退化，`scripts/eval_cn_degrade.py` → `results/tables/cn_degrade.json`：Top-1 从 **85.0%（s=0）→ 74.6%（s=1）**，门控通过率 92.0% → 83.4%；掉得最多的是 0.0→0.6 段（−7.3 pt），说明真正伤模型的是中等强度的糊与色偏，不是最后那点噪声。

**⑥ 真实照的逐类错误（只报不改）。** `data/splits/canteen_real` 那 100 张全是西餐（16 个类目录），按单菜页的口径（限制在 20 个西餐标签内）Top-1 **89.0%**，全开 116 类只有 71.0%——29 处错里 25 张的 top-1 落在那 20 类之外。逐类看**披萨最差：11 张错 5 张（0.545）**，其余错在 lasagna 0.833、donuts 0.857、french_fries 0.857、ramen 0.875；11 个限制口径的 miss 里 5 个是披萨（→ lasagna / hot_dog / grilled_salmon / pancakes），披萨这一类就是真实照的主要缺口（`scripts/eval_wide_real_detail.py` → `results/tables/wide_real_detail.json`）。

**⑦ 真实混合托盘的失败长什么样（只报不改）。** `data/splits/mixed_real` 只有 8 张，其中 5 张有菜、3 张空盘。整盘 P 60.0% / R 30.0% / F1 40.0%：pancakes 一次都没有被单独检出（总被 waffles 吃掉，4 张有 pancakes 的盘都只报 waffles），006（鸡翅 + 希腊沙拉）被中式类吸成可乐鸡翅 0.99，3 张空盘里 2 张有误检（donuts 0.94、farmhouse_pork 0.29）。这张表只够当失败清单，不够当评测集（`scripts/eval_mixed_real.py` → `results/tables/mixed_real.json`）。

**⑧ 反馈回流有了脚本。** `scripts/build_feedback_split.py` 读 `data/splits/feedback/labels.csv`，按 `mode` 分到四个标签空间（single / cn / wide / mixed），把每行物化成 `<mode>/<class>/<编号>_<原名>.jpg` 并写 `results/tables/feedback_split.json`；mixed 行的正例是 `corrected` 去掉 `removed`，若整行只有划掉（`corrected` 为空）就回落到 `predicted` 去掉 `removed` 并标 `weak_positive`。现有的 2 条样例都能落库（mixed 1 / single 1）。`src/foodcls/train.py` 已有 `--extra-train` + `--extra-weight`，接上去就能把纠正样本混进训练；**默认不自动训练**（§6 的反馈闭环仍然是记一条算一条）。

**⑨ 服务侧三件小事。** ① **HEIC**：装了 `pillow-heif` 并在 `read_image` 前注册 opener，iPhone 直出的 `.heic` 不再 400，`/api/health` 的 `heif` 字段可验；解析失败的文案统一成一句「无法解析这张图片，请换一张 JPG/PNG（/HEIC 照片）」。② **CORS**：加了 `CORSMiddleware`，默认放开（demo 无 cookie 可偷，token 走 query/header，小程序和隧道页面都从别的 origin 调），`FOODCLS_ORIGINS` 可收紧成白名单。③ **请求计数**：一个只统计 `/api/*` 的中间件把每个路径的 n / errors / 平均与最大耗时写进 `/api/health` 的 `requests` 块，单请求 > 3 s 或 5xx 打 WARNING——之前服务端一条日志都没有，出问题只能看 uvicorn 的访问行。

**⑩ 搭配先验 A/B（否）。** 见 5.3 末尾：同一套验证盘上每档阈值都领先（西 +1.4、食堂 +0.9），但逐类阈值不稳、演示托盘反而漏一样，净收益不到 1 pt，默认关闭。

**⑪ 文档两处订正。** 论文 §VI 原写「20 independent sigmoids」，实际餐盘头是 40 类，已改；`docs/HISTORY.md` 的章节号 12/13/14 重复过一次（第八~十一轮与第十二~十四轮撞号），已重排成 11–18。

**复现。**

```powershell
# 集成温度（验证集 2,000 张）
.\.venv\Scripts\python.exe scripts/fit_ensemble_temperature.py
# 22 类食堂头
.\.venv\Scripts\python.exe scripts/prepare_cn241_rice.py
.\.venv\Scripts\python.exe scripts/train_cn241.py --mode finetune --data-root data/splits/cn241_22 --classes results/tables/cn241_22_classes.json --init results/runs/cn241_all_pre/best.pt --epochs 8 --batch-size 64 --workers 4 --out results/tables/cn241_22_pre.json --save-dir results/runs/cn241_22_pre
# 22 类域头：重抽特征 → 重拟合 → 五集决策链
.\.venv\Scripts\python.exe scripts/extract_domain_features.py --ckpt results/runs/cn241_22_pre/best.pt --data-root data/splits/cn241_22 --out results/tables/domain_feats_22.npz
.\.venv\Scripts\python.exe scripts/fit_domain_head.py --feats results/tables/domain_feats_22.npz --tag 22
$env:EVAL_CN_CKPT='results/runs/cn241_22_pre/best.pt'; $env:EVAL_CN_TABLE='results/tables/cn241_22_classes.json'; $env:EVAL_CN_IN='data/splits/cn241_22/test'; $env:EVAL_CN_VAL='data/splits/cn241_22/val'; $env:EVAL_TAG='_22'
.\.venv\Scripts\python.exe scripts/eval_cn_other.py
.\.venv\Scripts\python.exe scripts/eval_domain_gate.py
# 诊断三件
.\.venv\Scripts\python.exe scripts/eval_wide_real_detail.py
.\.venv\Scripts\python.exe scripts/eval_mixed_real.py
.\.venv\Scripts\python.exe scripts/eval_cn_degrade.py --per-class 20
# 反馈回流
.\.venv\Scripts\python.exe scripts/build_feedback_split.py
```
### 5.8 测试时增强与代理域抽样波动

代理域是 1,000 张 clean 图按固定随机种子退化出来的**单次抽样**，因此有两个问题值得单独量化：换一种推理方式（TTA）还能补多少？换一个随机种子重抽代理域，绝对数会漂多少？`scripts/eval_tta.py` 把这两件事一起测了，结果写 `results/tables/tta.json`（每个模型 × 每个 split × 6 种视图组合，含 ECE）。

| 模型 | 推理 | test | canteen（种子 42） | canteen（种子 7） |
| --- | --- | ---: | ---: | ---: |
| E4（无外部数据） | 单视图 | 90.54 | 66.00 | 63.60 |
| E4 | 水平翻转 | 91.20 | 67.90 | 65.80 |
| E7（+Food-101N） | 单视图 | 91.66 | 71.60 | 67.60 |
| E7 | 水平翻转 | 92.46 | 72.60 | 69.20 |
| E7 | 五裁剪 | 92.90 | 71.40 | 69.80 |
| E7 | 多尺度（256/288/320） | 92.10 | 69.40 | 66.00 |

- **水平翻转最稳**：E4 在三列上 +0.66 / +1.90 / +2.20，E7 +0.80 / +1.00 / +1.60。只多一次前向，是性价比最高的一档。
- **五裁剪**对 test 和种子 7 最好（E7 92.90 / 69.80），但对种子 42 的代理域没有收益（71.40）；**多尺度**在代理域上反而掉 2.2 pt（69.40），因为把短边重采样到 320 会抹掉“模糊 + 降采样”这个域特征，等于把两种退化混在一起平均。
- **重抽种子**：E4 66.00 → 63.60，E7 71.60 → 67.60，绝对水平有 2.4–4.0 pt 的抽样波动；但 E7 − E4 的差只从 5.6 变到 4.0，方向不变。所以 71.6% 要按“单次抽样 ±2–4 pt”读，跨域差距本身是稳的。
- **部署取舍**：网页仍用三视角平均（256 / 320 / 方形拉伸），因为用户上传图的尺度不可控；离线评测里翻转最划算，所以命令行推理加了开关：`python -m foodcls.predict 图片 --ckpt ... --tta`（原图与水平翻转的概率取平均，多一次前向，见 `src/foodcls/predict.py`）。

复现：

```powershell
# 先造第二份代理域（种子 7），只写 data/splits/canteen_s7，不动原来的 canteen
.\.venv\Scripts\python.exe -c "import sys; sys.path.insert(0,'src'); from foodcls.data import make_canteen_proxy; make_canteen_proxy('data/splits/canteen_clean','data/splits/canteen_s7', seed=7)"
# 8 种视图 × 3 个 split × 每个 checkpoint，约 11 分钟/模型
.\.venv\Scripts\python.exe scripts/eval_tta.py --ckpt results/runs/resnet18_last_stage_aug/best.pt --ckpt results/runs/resnet18_last_stage_aug_f101n/best.pt --splits test canteen canteen_s7
```

### 5.9 包装照不是菜：一个否决头

网页上线后被问到的第一类失败不是"认错菜"，而是**商品包装正面照**：一盒冷冻披萨的盒盖上印着披萨，20 类头答"pizza 98%"，食物门控也答"是食物"——两个模型都没错，只是问题问错了。原来的 `src/foodcls/packaging.py` 是一个 numpy 启发式（长直强边缘比例 + 细纹理密度），在 62 张超市包装照上命中 **0** 张。

换成和食物门控同一套做法的线性头：512 维 avgpool 特征（取**整帧**那一路视图，因为包装照是"整件东西"），一层逻辑回归，不需要额外前向——这 512 维本来就在六视图那一次推理里算出来了。

- **数据**：正样本 79 张 = 负样本库里的 17 张包装 + 归档的 62 张商品照；负样本 3,700 张食物照（train 2,000 / clean 1,000 / 真实 100 / test 600）。权重在 `results/tables/packaging_linear.json`，部署副本在 run 目录的 `packaging.json`。
- **留出评估**（对 62 张做 5 折，17 张旧包装留作另一域）：AUC **0.994**，同一操作点（p ≥ 0.80）召回 **79%**；食物被误标包装的比例 0.5–0.7%（train/clean），**真实食堂照 0/100**。
- **端到端**（`results/_pkg_sweep.py`，走 HTTP）：62 张包装照 **0 张再被判进范围**（改之前是 36/62，最离谱的一张报 pizza 98%），其中 50 张给出"这是商品包装"的专门文案，另外 12 张食物门控本来就判非食物；17 张旧包装同样 0 张进范围；真实食堂照仍是 95/100，**没有一张**被误标成包装；300 张代理域 285/300，包装标记 0。
- 否决只在**食物门控已经说"是食物"**时生效：门控说没有食物时，它自己的文案更准确（46 个被标包装的负样本里有 43 个属于这种情况，都是餐巾、菜单牌、空盘）。
- 和食物门控一样，这个头也是在 **Food-101N 主干**（`resnet18_last_stage_aug_f101n`）的整帧特征上拟合的；换主干要重抽特征重拟合，直接沿用旧 json 只会更差，而且不会报错——`/api/health` 只检查文件在不在。
- 复现：`results/_pkg_views.py`（抽特征）→ `results/_pkg_final.py`（拟合、写 json）→ `results/_pkg_publish.py`（拷进 run 目录）→ `results/_pkg_sweep.py`（端到端）。

局限：62 张正样本是同一种拍法（商品正面、白底、印刷体），所以"认出这一类包装照"是可靠的，换成实拍货架上的包装则只有 1/17 会被专门标为包装（其余仍被门控以"没找到菜"拒掉，只是文案不专门）。要提升，得补实拍包装负样本，而不是重训这个头。

### 5.10 这些数字有多稳：置信区间与配对检验

前面每一格都是有限样本上的点估计：test 5,000 张、代理域 1,000 张、真实照片 100 张。`results/_stats.py` 直接读缓存的每图六视图 logits（`results/_ens_<run>__<split>.npz`，不用 GPU、不跑数据），给出 4,000 次 bootstrap 的 95% 区间和同一批图片上的精确 McNemar 检验，结果写 `results/tables/stats.json`、说明写 `results/REPORT_stats.md`。

| 划分 | E4 | E7 | 五模型集成 |
| --- | ---: | ---: | ---: |
| test（5,000） | 90.5 [89.7, 91.4] | 91.7 [90.9, 92.4] | 93.4 [92.7, 94.1] |
| canteen 种子 42（1,000） | 66.0 [63.1, 69.0] | 71.6 [68.8, 74.3] | 74.2 [71.5, 76.9] |
| canteen 种子 7（1,000） | 63.6 [60.6, 66.7] | 67.6 [64.6, 70.6] | 71.4 [68.5, 74.3] |
| 真实照片（100） | 85.0 [78.0, 92.0] | 91.0 [85.0, 96.0] | — |

（表中都是**单视图**口径，与 §5.8 一致；网页实际用的是六视图平均，E7 在 test 上 93.4、代理域 73.0、真实照片 95.0。）

- **外部数据的收益是稳的**：E7 比 E4 在 test 上 +1.1 pt（McNemar：223 张修对 / 167 张改错，p = 0.005）、代理域 +5.6（p < 0.001）、重抽种子 +4.0（p = 0.005）。三处都显著，是整个课题里唯一在两种代理抽样上都站得住的改动。
- **去重不显著**：E7 与 E8 在 test / canteen / canteen_s7 上分别翻掉 119/125、65/58、63/72 张，p = 0.49–0.75。也就是说 460 张近重复对结果没有可测影响——和之前"泄漏只值 0.1 pt"一致，可以放心这样写。
- **五模型集成是唯一稳定压过单模型的改进，并且已经上线**：test +1.7、代理域 +2.6 / +3.8，对 E7 的 p 分别是 < 0.0001 / 0.003 / 0.0002。网页的单菜页现在默认就是这五个模型平均 logits，配一个在 val 上拟合的统一温度 0.63（`results/tables/ensemble_calibration.json`）：test 94.40% / ECE 1.52%、代理域 76.10% / ECE 2.63%、重抽种子 73.50% / ECE 4.35%，比 E7 单模型的 ECE 2.75% 更好而不是更差。代价是五倍前向，实测六视图一次 18.7 ms 对 4.5 ms——在 GPU 上对交互没有影响，所以不值得为此省。打包多四个 42 MiB 的 checkpoint（`dist` 从 169 MB 涨到约 340 MB），启动时可以用 `start_demo.ps1 -NoEnsemble` 或 `FOODCLS_ENSEMBLE=0` 退回单模型。
- **真实照片 100 张，区间有 ±5 pt**：E7 91.0% 与 test 91.7% 在统计上不可区分，这正好说明这批图更像"干净网图"而不是食堂托盘照；用它只能看方向。
- **门控**：131 张真负样本拒掉 98.5% [94.6, 99.6]，100 张真实菜保留 95.0% [88.8, 97.8]。换成 Food-101N 主干 + 食物门控之后拒识率上来了，但两个区间现在有重叠（94.6–97.8 这一段）：漏掉的 2 张是门控自己也判不准的饮料杯 / 甜品柜，靠调阈值分不开，得补负样本。

复现：

```powershell
.\.venv\Scripts\python.exe results/_stats.py
```

## 6. 网页演示

> 本节所有命令都在 **food_project 根目录** 执行（先 `cd "E:\项目作业\food_project"`）。
> 或者直接双击项目根目录的 `启动网页演示.cmd`，它会自己切到正确目录并打开浏览器。

```powershell
cd src
.\.venv\Scripts\python.exe -m foodcls.app      # 默认 http://127.0.0.1:8000
```

- 支持点击/拖拽上传照片，也可从示例缩略图中选择（示例图来自未参与训练的代理域）。
- 右侧输出 Top-3：中文菜名、英文类名、类别概率、估算热量区间。被接受的结果无论第一名多确定都列满 3 个候选（接口里的 `top3` 传 `min_conf=0.0`）；置信度低于 0.55 时区间自动放宽（+10%），概率低于 10% 的候选仍会列出、各自带热量区间，但标「概率很低 · 仅作参考」。被拒识的照片（不是菜 / 不在范围内 / 包装照）仍沿用 10% 噪声过滤：最高分都不过 10% 时不列候选，过线的保留。
- **份量切换**：可选"小份 / 常规 / 大份"（0.7× / 1.0× / 1.35×），切换时只在前端重算区间、不重新推理，演示时很快。
- **自定义重量**：在"重量"框里填这一份的实际克数（10–2000 g），每个候选菜品的区间立刻按 `k_c × 克数 / 100` 重算，同样不重新推理；此时份量档自动置灰，点份量档或"清除"就回到按份量估算。知道打了多少克时，这一项比份量档准得多。
- **混合餐盘模式**：点"混合餐盘 · 多标签"切换。模型同时认识 20 道西餐、食堂的 20 道菜和米饭（共 41 类，见 5.3），中西混搭也能拆；识别后有哪几样菜就显示几张卡片，每张卡片可单独选"小份 / 常规 / 大份"或直接填克数（填克数时份量档置灰），下方"整盘合计"实时把各部分区间相加；示例缩略图是合成拼盘、标注真值，17 张里 10 张是西餐盘、7 张食堂盘 / 中西混搭，title 上标「食堂」「中西」；纯食堂托盘的结果会说明克数是按食堂常见份量估的。"随机示例"按钮在两种模式下都保留，混合模式下从拼盘示例里抽。
- **分格托盘模式**：第五个标签「分格托盘 · 逐格识别」切到同一个 22 路食堂头，但先把照片按 2×2 切成四格、每格内缩 4%，再逐格做「Resize 256 + CenterCrop 224」翻转 TTA 取 softmax。它解决的是混合餐盘头那套整图多标签在真实塑料托盘上的问题：整图读一张四格托盘只会报出一样菜（实测这张只给「西红柿炒鸡蛋」），逐格读能报出「左上格 米饭 0.948 / 右上格 农家小炒肉 0.793 / 左下格 西红柿炒鸡蛋 0.768 / 右下格 包子 0.539」，合计 1122 kcal（920–1330，700 g）。每格独立一张卡：角标写「左上格 / 右上格 / 左下格 / 右下格」，卡里可单独选小份 / 常规 / 大份或直接填克数，整盘合计实时相加，改克数走 `/api/tray/total` 且保留格子角标。三个阈值：单格保留门槛 `TRAY_MIN_PROB=0.30`、清单外兜底 `TRAY_OTHER_FLOOR=0.35`（`p(其它中餐)` 高于该格最佳命名类时判「清单外的菜」，不给热量）、四格合计时米饭按 116 kcal/100 g 计。**它认不出的两类是结构性的**：虾仁和干煸豆角不在 20 道菜单里（豆角在菜单里但训练样本是盘装整条豆角，托盘里的碎豆粒域差太大），实测会落到「其它中餐」（豆角格最佳答案就是它，0.94）或近类（包子 / 农家小炒肉），这正是「清单外兜底 + 逐样可编辑」要处理的情况。示例图库 `data/splits/tray/`（`data/*` 不进 git），`?tsample=<文件名>` 深链可直接打开；单格读法在 50 张合成 2×2 托盘、200 格上的 top-1 是 100%（中心裁剪 + 内缩 4%；整图读法命中率只有 72%），CPU 上四格共约 90 ms。
- **没菜的照片**：空托盘、饮料杯、菜单牌、人手这类图，只靠“换视角还认不认同一道菜”拦不住（旧主干下 131 张里 67 张照样过 0.32）。推理时会先过一个 512 维特征上的食物/非食物线性门控（p ≥ 0.20），两个信号都不过才判“这张照片里没找到菜”，并说明不在识别范围里；端到端 123 张真负样本只放过 2 张（改之前 66 张），100 张真实菜保留 95 张、top-1 从 91% 升到 95%。这道门对「全部菜系 · 116 类」和「混合餐盘」两个标签同样生效（负样本 70 / 123 → 8 / 123 与 3 / 123，见 5.4.1）；混合模式下它一命中就整盘不列菜、热量记 0。门控拟合在 Food-101N 主干（`resnet18_last_stage_aug_f101n`）的特征上，换主干必须同时换 `foodgate.json`，否则两个头会静默失效（`/api/health` 的 `food_gate.enabled` 会变成 false）。
- **商品包装**：盒盖、桶身印着披萨的包装照会让两个模型都说“是食物”。另有一个整帧特征上的包装否决头（p ≥ 0.80），命中时改说“这是商品包装或食品标签”，不给品类和热量。
- **范围提示**：若这张照片三个取景下的判断互相矛盾（见 5.4），标题会变成"大概不是这 20 道菜"，候选标"仅供参考"，并说明哪些菜不在支持范围内；页面上也有"看看这 20 类都是哪些菜"可展开对照。
- 手机照片按 EXIF 自动转正；上传上限 15 MB、分辨率上限 4,000 万像素（超过直接 413，防解压炸弹），非图片或损坏文件会返回中文错误提示；窄屏自动单栏。
- **116 类模式**：第三个标签"全部菜系 · 116 类"切到 Food-101 + 15 道中餐的宽模型（见 5.5），适合拍食堂以外、甚至国外的菜（北京烤鸭、西班牙海鲜饭、石锅拌饭、越南河粉），中餐名菜（麻婆豆腐、宫保鸡丁、回锅肉、水煮鱼等）也能认；示例缩略图来自官方 test 集与中餐实拍。这一模式只用于扩大覆盖面，课程协议与论文里的数字仍以 20 类模型为准。
- **食堂家常菜模式**：第四个标签「食堂家常菜 · 21 道」切到 CNFOOD-241 上训的家常菜模型（见 5.7、5.7.9），拍西红柿炒鸡蛋、酸辣土豆丝、红烧肉、地三鲜这类窗口菜时用它，比前两个模式准得多（主干先在 241 类上预训练，22 路 test Top-1 80.54%，第一版 75.40%）。分类头是 22 路：20 道菜 + **米饭** + 一类「其它中餐」——米饭单列之后，托盘里那碗饭终于能算热量了（不再被算成「不是这 20 道」）；`p(其它中餐) >= 0.40` 或它直接夺冠时，页面会说「这张看起来不在食堂模式的 21 道清单里」，并建议切到 116 类标签；门控分数先扣掉桶的质量再取最差视角，阈值 0.4088（域头 ≥ 0.90 时放宽到 0.36），清单内接受 90.4%、清单外中餐 20.6% 仍被硬套成某道菜（见 5.7.9 的五集表）。它**只认识这 21 道**，饺子/汤包仍会被认成包子、回锅肉会被认成农家小炒肉（分菜数字在 5.7.1 末尾）。示例缩略图来自 CNFOOD-241 test 集（未参与训练），深链 `?csample=<类名>__0000.jpg` 可直接打开某道菜的示例（米饭没有示例图）。它还多了一道**域判别**（5.7.2，22 类骨干上重拟合见 5.7.9 ③）：用同一份主干特征判断「这像不像食堂中餐」，p < 0.2868 就直说「这张看起来不是食堂窗口的家常菜」并建议换标签——披萨、汉堡、薯条、蛋糕基本全挡，真实西餐照被硬套成炒菜的比例从 21% 降到 10%。域判别只看菜系、不看「是不是清单里的菜」，宫保鸡丁这类仍是桶的活；**标签仍然要手动切**，自动切换没做。
- **连锁参考**：每个候选下方给出最接近的麦当劳（中国）菜单项实测热量（见 5.6），结果区下方还可展开完整菜单（89 项，可搜索、按类别筛选）；这一栏只作对照，不改变上面的区间计算。
- **结果不对？**：五种模式的结果卡底部都有"结果不对？点这里告诉我们正确的菜"，选好真实类别（或"照片里没有菜""我也说不准"）提交，图片和这一对标签会存进 `data/splits/feedback/`（`labels.csv` 一行 + 同名 jpg）。可选类别跟着模式走：单菜 20 类、全部菜系 116 类、食堂 21 道（20 道菜 + 米饭）、混合餐盘与分格托盘**可多选**。食堂模式的纠正以 `mode=cn` 落库，跟着 21 道清单走，可直接用于以后微调（选一样加进小标签，点标签移除）；`scripts/build_feedback_split.py` 会把 `labels.csv` 按模式拆成可直接当 `--extra-train` 用的目录（见 5.7.9 ⑧）。混合餐盘还会把模型判断出的每样菜列成橙色小标签（"模型说这盘里有"），**点一下就划掉**——用于"这盘里其实没有这道菜"的负反馈，再点一次恢复；划掉的菜和加进来的菜互斥，提交时分别写进 `corrected`（分号连接，可留空）和 `removed`，两者至少填一个。文件名规则：有正确菜时 `<首个类名>+<其余数量>`，只有划掉时 `minus_<首个类名>`。接口是 `POST /api/feedback`（multipart：`file` 或 `sample`、`predicted`、`corrected`、`removed`、`note`、`mode`），`GET /api/feedback` 返回总条数、分模式条数（`by_mode`）和带划除的条数（`with_removal`）。CSV 列：`timestamp,file,predicted,corrected,removed,note,source,mode`；表头与当前列不一致时旧文件会被改名为 `labels_legacy_<时间>.csv` 保留。示例图也能提交（服务端按三个图库依次解析文件名）。这是唯一能把"真实食堂域 + 人工真值"攒起来的入口，所以只记录、不自动训练。结果不确定（门控说“大概不是”或 top-1 低于 0.55）时，top-3 列表本身就是一张表：每个候选后面变成可点的“其实盘里是”，点一下就算提交（`predicted` 是模型的第一名，`corrected` 是点的那道菜），省掉展开表单那一步。攒到一批之后跑 `python scripts/feedback_report.py`，输出 `results/REPORT_feedback.md`（最常被认错的配对、被划掉的菜、按被纠正次数排序的补拍清单）与 `results/tables/feedback_report.json`。
- 指定其他权重：设置环境变量 `FOODCLS_CKPT`（单菜）、`FOODCLS_MIXED_CKPT`（混合）、`FOODCLS_WIDE_CKPT`（116 类）与 `FOODCLS_CN_CKPT`（食堂 22 路权重）；`FOODCLS_ENSEMBLE=0` 关掉五模型集成（退回单模型，见 5.7.9 ①）；`FOODCLS_ORIGINS` 收紧 CORS 白名单（默认 `*`）；端口：`PORT`；监听地址：`FOODCLS_HOST`（默认 0.0.0.0）；访问口令：`FOODCLS_TOKEN`（不设就是开放的，见下一条）；其它中餐阈值用 `FOODCLS_CN_OTHER`（默认 0.40），21 路门控阈值用 `FOODCLS_CN_SCOPE_21`（默认 0.4088），域判别头路径用 `FOODCLS_DOMAIN_HEAD`（默认 results/tables/domain_head.json）、阈值覆盖用 `FOODCLS_DOMAIN_THRESHOLD`（默认 0 = 用文件里的 5% 分位值）；门控文件路径 `FOODCLS_GATE` / `FOODCLS_PACK`（默认跟着 `FOODCLS_CKPT` 所在 run 目录走，换主干时一并改）。
- **默认没有登录/鉴权**：能连到这个端口的人都能上传图片、看识别结果和热量估算。绑 0.0.0.0 只适合可信的局域网（比如自己宿舍的 Wi-Fi）或自己临时开的隧道，演示结束把进程关掉即可。要在公网放几天，启动前设 `FOODCLS_TOKEN=一串随机字符`：之后第一次访问用 `https://…/?token=那串字符`，服务会种一个 7 天有效的 cookie，以后的请求（含页面里的上传）都带它；没口令的请求一律 401。
- 一键启动（绑定 0.0.0.0，并把本机全部可用 IP 打印出来）：

```powershell
powershell -ExecutionPolicy Bypass -File scripts/start_demo.ps1 -Open
```

### 6.1 让别人使用这个网页

三种方式，按场景选：

1. **同一 Wi-Fi（课堂演示最快）**：运行 `scripts/start_demo.ps1`，窗口里会打印 `same Wi-Fi : http://192.168.x.x:8000`，把这个地址发给同学，手机/电脑浏览器直接打开，上传照片即可。保持该窗口不要关。若对方打不开，首次需在**管理员** PowerShell 放行端口一次：
   ```powershell
   New-NetFirewallRule -DisplayName 'FoodDemo 8000' -Direction Inbound -Protocol TCP -LocalPort 8000 -Action Allow
   ```
   这是私有地址，仅同一局域网可达；公共 Wi-Fi 若开了"客户端隔离"则连不上，可用手机热点。

2. **对方在自己电脑上跑（交作业/离线评审）**：运行 `scripts/package_demo.ps1` 生成 `dist/FoodDemo.zip`（330.1 MB / 292 项，含代码、单菜的五模型集成（5 份 `best.pt` + `results/tables/ensemble_calibration.json`，见 5.7.9 ①）、多标签 41 类 tray 头（20 西餐 + 20 食堂 + 米饭，`plate41_tray2`）、116 类、食堂 22 路（20 道 + 米饭 + 其它中餐）各一份 `best.pt` 与温度校准文件、单菜主干上的食物门控与包装头（`foodgate.json` / `packaging.json`）、食堂的域判别头 `results/tables/domain_head.json`、五套示例图（含 17 张混合盘与 1 张真实四格托盘）、启动脚本、小程序工程和 README.txt）。没有食堂权重时打包脚本会跳过它，页面自动少一个标签。对方解压后装 Python 3.10+，执行：
   ```powershell
   python -m venv .venv
   .venv\Scripts\python.exe -m pip install -r requirements.txt
   powershell -ExecutionPolicy Bypass -File start_demo.ps1 -Open
   ```
   没有 NVIDIA GPU 也能跑（CPU 单张约 16–25 ms，页面完全够用）。

3. **任何网络都能用（公网临时链接，可选）**：不想让大家连同一个 Wi-Fi 时，用 Cloudflare 快速隧道把本机端口映射成一个公网 HTTPS 地址——不需要公网 IP、不用改路由器、不用买服务器：
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts/start_public.ps1
   ```
   脚本先确认服务在跑（没跑就自己拉起来），首次运行自动下载 `tools/cloudflared.exe`（约 50 MB），然后打印 `https://xxx.trycloudflare.com`：手机用移动数据、或换一个完全不同的 Wi-Fi，都能直接打开。关闭窗口即失效。
   - 链接是**临时**的：每次重启脚本都会换一个新地址（免费快速隧道不支持固定子域名）。**要一个永久不变的地址**，见 [`docs/永久公网地址.md`](docs/永久公网地址.md)：三条路线（Cloudflare Named Tunnel + 自己的域名 / Tailscale Funnel / ngrok 免费固定域名）、费用与限制对比，以及配套脚本 `setup_cloudflare_tunnel.ps1`、`start_permanent.ps1`、`start_funnel.ps1`、`start_ngrok.ps1`。
   - 链接是**公开**的：没有登录校验，拿到链接的人都能上传图片并看到识别结果；演示结束按 Ctrl+C 关掉。
   - 流量由 Cloudflare 中转并终结 TLS，本机只监听 127.0.0.1，所以**不用改防火墙**；反过来，此时局域网里的其他人也打不开 127.0.0.1 这个地址，要用隧道的公网地址。

- 一键截图（启动服务 → 截取带识别结果的页面 → 关闭服务）：

```powershell
powershell -ExecutionPolicy Bypass -File scripts/demo_screenshot.ps1
```

命令行单图预测：

```powershell
cd src
.\.venv\Scripts\python.exe -m foodcls.predict ..\data\splits\canteen\fried_rice\<文件名>.jpg
```

### 6.2 手机上用（二维码 / 添加到主屏幕）

桌面版页头右上角有一个二维码，扫码即可打开当前地址（二维码由 `/api/qr.png` 用 segno 现场生成）：页面会请求 `/api/share_url`，有正在运行的公网隧道时优先编码公网地址（`scripts/start_public.ps1` / `start_permanent.ps1` / `start_funnel.ps1` / `start_ngrok.ps1` 会把公网地址写到 `dist/public_url.txt`，也可用环境变量 `FOODCLS_PUBLIC_URL`），没有隧道时回退到本机局域网地址（`/api/lan_urls`，同 Wi-Fi 手机可直接扫码）。页面每 5 秒检查一次，隧道启动或重启后二维码会自动换成新地址。一键公网版：双击 `启动公网演示.cmd`（等价于 `powershell -ExecutionPolicy Bypass -File scripts\start_public.ps1 -Open`）。**Cloudflare 快速隧道的公网地址每次重启都会变**；要固定地址见 `docs/永久公网地址.md`。要在投影上放大展示，启动时加 `-Qr`，会把二维码写到 `dist/phone_qr.png` 并自动打开：

```powershell
powershell -ExecutionPolicy Bypass -File scripts/start_demo.ps1 -Qr
```

手机上的页面是同一份单页应用：≤560 px 时自动变成单列、缩略图 3 列，"选择图片"会直接调起相机。页面还带了 PWA 的 `manifest.webmanifest` 与 `sw.js`：在 HTTPS 或 localhost 下可以在浏览器菜单里选"添加到主屏幕"，像 App 一样从桌面图标打开，静态外壳离线也可用（`/api` 请求永不缓存，识别永远走实时推理）。**注意**：局域网 http 地址下浏览器仍能打开并"加书签式图标"，但 PWA 安装提示要求 HTTPS，这是浏览器限制，不是页面没写。

### 6.3 微信小程序版

`miniprogram/` 是一个原生小程序工程（单页，单菜 / 混合餐盘两个 tab，份量、克数、整盘合计都有），用微信开发者工具"导入项目"选这个目录即可运行。它调用的是同一套接口：`/api/predict`、`/api/mixed/predict`、`/api/mixed/total`，所以识别结果与网页完全一致。**完整的上手指南**（装工具、导入、模拟器/真机、公网地址、发布与备案、报错对照表）见 [`docs/微信小程序上手指南.md`](docs/微信小程序上手指南.md)。

使用前只改一个文件 `miniprogram/config.js`：

```js
module.exports = { BASE_URL: "http://192.168.1.23:8000" };
```

- **开发者工具里调试**：填电脑的局域网 IP，并在"详情 → 本地设置"勾选 **不校验合法域名**，直接就能跑。
- **真机 / 发布**：小程序的 `wx.request`/`wx.uploadFile` 只允许 **HTTPS + 已备案域名**，所以需要一个公网 HTTPS 地址（自己的域名 + Named Tunnel，或云服务器），再到小程序后台把该域名加进 request 与 uploadFile 合法域名。局域网 http 地址在真机开发版里可以靠"不校验合法域名"临时用，但正式发布不行（详见上手指南第 10 节）。
- 小程序不需要另建模型：后端仍是本项目的 FastAPI 服务，GPU/CPU 都在电脑上，手机只负责拍照和展示。

### 6.4 演示视频（3 分钟）

课程要求 2–5 分钟的演示，展示模型在**未参与训练的新样本**上的效果。分镜表、口播稿、每个镜头的确切数字和录制前检查清单都在 [`docs/演示视频分镜.md`](docs/演示视频分镜.md)，这里只列要点：

- 素材是 `data/external/demo_shots/` 下 11 张图（网图 623 张里的、16chinese 的、CNFOOD-241 的 OOD 集），全部未参与训练；`scripts/prepare_demo_upload.py` 会把它们复制成中文文件名到 `data/external/demo_upload/`，拖拽时认得出是哪道菜。
- 录屏只能自己录：本机没有 ffmpeg，Edge 只能 headless 截图。用 `Win + G` 或手机拍屏幕，浏览器 F11 全屏。
- **录之前跑一次** `python scripts/check_demo_shots.py`：它把 11 张图按 4 个标签重放一遍，与 `results/tables/demo_shots.json` 逐项比对 `in_scope / threshold / domain / suggest / top / prob / plate_kcal`。重训或重校准之后分镜里的数字会静默失效，这个脚本是唯一能发现它的地方（漂移 exit 1，`--update` 覆盖基线）。
- 混合餐盘那一段故意留了一个失败案例（汉堡和薯条这版都对了，却又多报一份糖醋排骨：它的「清单外」分数 0.986 差 0.004 没到 0.99 的守门线），讲"多标签仍会多报"比讲"很准"更可信。部署的 41 类餐盘头 val plate-F1 是 59.8（旧 40 类头 54.5；搭配先验的 A/B 版能到 56.3，但逐类阈值不稳，没上线，见 5.3 末尾）。
- 不要念推理耗时：payload 里没有 `elapsed_ms`，网页上的 1.25 s 含上传、随机器变化。

## 7. 论文

`paper/main.tex` 为 IEEE Conference 模板的英文论文，正文中的每个数字都由 `paper/numbers.tex` 的宏提供，该文件由 `scripts/make_paper_numbers.py` 从实验结果自动生成，保证论文与代码结果一致。

正文按节拆在 `paper/sections/`（`00_preamble` … `08_conclusion`），`paper/main.tex` 由 `paper/_assemble.py` 拼出来：改节文件再重拼，**不要手改 main.tex**，否则下次拼装会覆盖。

```powershell
python scripts/make_paper_numbers.py   # refresh the numeric macros in paper/numbers.tex
python paper/_assemble.py              # glue paper/sections/*.tex into paper/main.tex
cd paper
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

## 8. 热量区间怎么来的

每类菜品有两个先验：每 100 g 热量 `k_c` 与食堂常见份量 `m_c`（见 `src/foodcls/classes.py`）。点估计为 `E = k_c * m_c / 100`；区间为 `E * (1 ± s)`，其中 `s = 0.15`，当 Top-1 概率小于 0.55 时再增加 0.10。选"小份/大份"时先把 `m_c` 乘以 0.7 或 1.35 再算（等价于整段区间等比缩放，因为绝对误差主要来自份量而不是每 100 g 热量）；若在网页"重量"框直接填了实际克数 `m`，则用 `E = k_c * m / 100`，份量档不再生效，剩下的 ±15% 只反映做法差异与识别置信度。该数值只反映"常见份量 × 常见做法"的粗略范围，不能替代实际称重或实验室营养分析，页面上也做了同样说明。

## 9. 说明与致谢

- Food-101 数据集仅用于课程学习与研究，版权归原作者所有；使用时请遵守其许可条款。
- Food-101N 的清洁标注来自 CleanNet（作者本人发布在 Kaggle），本项目只用了其中 20 类子集作为下游微调数据，见 5.8 节。
- 16 道中餐来自 Kaggle 数据集 `patzer0/16-famous-chinese-dishes`（见 5.5 节），版权归原作者。
- CNFOOD-241（食堂 20 道，见 5.7 节）以 CC BY-NC 3.0 发布，部分图片源自 ChineseFoodNet，**仅限非商业用途**；本项目只在本地做实验，数据不随代码分发。各项数据的来源、许可以及"本项目未再分发任何图片"的说明集中在根目录的 `NOTICE`。
- ChineseFood172 未使用（获取与许可需自行确认），本项目类别选择偏向国内食堂常见菜品。
- 食堂代理域是对公开图像的合成退化，用于受控的跨域对比；真实食堂照片的接入方式见第 3 节。
