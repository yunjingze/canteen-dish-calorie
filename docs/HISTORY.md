# FoodCLS 历轮记录与细节（归档，截至 2026-11-21 第十一轮）

> 归档文件：这里是 2026-11-19 第七轮结束时 HANDOFF.md 的完整内容——历轮过程、被否掉的方案、每轮的数字都在这里。**现行状态见 ../HANDOFF.md**。除补写历史细节外不再更新。

> 以下为原文照录（第一段是第七轮结束时的现行状态快照，之后逐轮倒序）。

## 0. 项目一句话
Windows 上的食品识别 + 热量估算网页应用：FastAPI 后端 + PyTorch resnet18 多套头 + 前端网页（4 个识别模式标签）。工作目录 E:\项目作业\food_project（注意：venv 在 E:\项目作业\.venv，不在项目内）。

## 1. 当前进度快照（重要）
**四个识别模式全部可用**：
- ① 20 类西餐（Food-101 课程 + Food-101N 清洁标注微调）+ 热量：results/runs/resnet18_last_stage_aug_f101n/best.pt（**不是**旧 resnet18_last_stage_aug），三视图门控阈值 0.32 + 食物门控 0.20 + 包装否决头 0.80；端到端 123 张真负样本只放过 2 张，100 张真实菜保留 95、top-1 95.0%。
- ② 混合餐盘（多标签，托盘上多道菜）：results/runs/resnet18_multilabel_plate40/best.pt，**40 类（20 西餐 + 20 食堂）**，sigmoid 阈值 0.35。
- ③ 116 类宽模型（含 16 道中餐）：resnet18_food101_cn116/best.pt，T=0.819，融合 0.20 的 20 类后验。
- ④ 食堂家常菜 **21 路**（20 道 + 「其它中餐」桶）：**cn241_21_pre/best.pt**（241 类预训练主干微调，T=0.778），门控阈值 **0.4088**（扣桶质量后的最差视图分数），桶阈值 0.40；外加**域判别头**（512 维特征 + 逻辑回归，阈值 **0.3524**）先挡掉非中餐。第一版（cn241_21，门控 0.3445、域头 0.2554）作为对照保留，见 §1 第七轮。

**最新（2026-11-19，第七轮）：食堂头换 241 类预训练主干（上线）**
- 起因：21 路一直从 Food-101N 主干热启动，主干没见过大多数中餐，弱类（白斩鸡 58.8%、糖醋排骨 64.1%）救不回来。改成先在 CNFOOD-241 全部 241 类上预训练，再回到 21 路。
- 预训练：scripts/prepare_cn241_all.py（train600x600 按 90/10 切）→ data/splits/cn241_all，train 153,746 / val 17,122 / test 20,943；scripts/train_cn241.py --mode finetune 从 f101n 热启动、分类头重初始化，5 epoch、batch 64、--workers 0，783/874/807/783/1723 s，2h32m；best val 70.94%，test top-1 69.27% / top-5 91.54% / ECE 2.56%，T=0.822。run results/runs/cn241_all_pre，表 results/tables/cn241_all_pretrain.json。
- 21 路微调：--init cn241_all_pre/best.pt，8 epoch、batch 64、--workers 0，best epoch 7，val 87.08% / macro-F1 88.45%，test top-1 **79.83%** / top-5 97.64% / ECE 5.11%，T=0.778（第一版 75.40%，+4.43 pt）。run results/runs/cn241_21_pre，表 results/tables/cn241_21_pre.json。弱类：白斩鸡 77.1%、木须肉 83.5%、糖醋排骨 71.0%、青椒肉丝 72.5%、农家小炒肉 76.3%、桶召回 66.5%。
- 门控重测：rob20r（每视图 p20/(1−p_other) 最差视图）验证集 5% 分位 = **0.4088**（rob21 0.4008、rob20 0.2626，scripts/search_cn_other_rule.py → results/_search_pre.log）。
- 域头重拟合（换主干必须重抽）：scripts/extract_domain_features.py --views 1 → results/tables/domain_feats_pre.npz（37,550 条），scripts/fit_domain_head.py --mode mean --tag pre → domain_head_pre.json：C=0.1、阈值 **0.3524**、val AUC **0.9857**（旧 0.974）、keep_cn 95.0%、reject_west 92.6%；单头 cn_te 90.4% / f101_te 6.8%（旧 14.4%）/ real 30.0% / neg 29.0% / cn_ood 72.8%。
- 完整决策链（eval_domain_gate.py，五集）：清单内 **88.9%**（只算门控+桶 91.6%；旧 89.6/91.3）/ 清单外中餐 **16.1%**（旧 20.8）/ 没见过的中餐 **22.8%**（旧 31.5）/ 非中餐 **5.1%**（旧 9.7）/ 真实西餐照 **12.0%**（旧 13.0）。表 results/tables/domain_gate_pre.json。代价：清单内 −0.7 pt，换来四列全面下降，且被接受照片 top-1 +4.4 pt。
- 代码：src/foodcls/app.py 的 DEFAULT_CN_CKPT=results/runs/cn241_21_pre/best.pt、CN_SCOPE_THRESHOLD_21 默认 0.4088（注释同步）；results/tables/domain_head.json 已换成新头，旧头备份为 domain_head_v1.json。评测脚本 eval_cn_other.py / eval_cn_other_extra.py / search_cn_other_rule.py 支持 EVAL_CN_CKPT / EVAL_TAG；fit_domain_head.py 支持 --tag，eval_domain_gate.py 支持 TAG。
- 训练日志：results/_train_all241.log、results/_train_21pre.log（原为 UTF-16LE，2026-11-19 已转 UTF-8）；评测日志 results/_domain_gate_pre.log。
- 睡眠事故：11-18 23:57 进入 Modern Standby、11-19 10:02 才唤醒，21 路 epoch 5 被记成 36,412 s（其余 228–411 s）——这是墙钟不是算力，见 README §5.7.3「踩过的坑」。
- 文档：README 新增 §5.7.3（数据/两次训练/弱类/门控与域头/决策链表/复现/踩坑），§5.7.1 与 §5.7.2 标注为第一版历史。
- 待做：pytest 全量、scripts/package_demo.ps1 换 cn241_21_pre 后重打包、重启 8000 并验 /api/health。
**上一轮（2026-11-18，第六轮）：宽头换主干——认真试过，结论是不换**
- 起因：第四轮把 20 类那条线的主干换成了 Food-101N 清洗标签重训的 resnet18（f101n），于是问 116 类宽头要不要也跟。看着划算：整个应用只剩一个主干家族，而且 15 道中餐每类只有几百张，起点强一点也不亏。
- 三种配方（scripts/train_wide.py，均 6 epoch、batch 96、workers 2、lr 头 1e-3 / 主干 1e-4）：(a) 只用 f101n 的 20 行按类名搬进 116 行头、其余 96 类随机初始化 → results/runs/resnet18_cn116_f101n；(b) 主干 f101n + 现役 116 行头整块搬入（`--init "…f101n/best.pt,…resnet18_food101_cn116/best.pt@head"`）→ results/runs/resnet18_cn116_f101n_hybrid；(c) 在 (b) 上续 4 epoch（lr 5e-4 / 5e-5）→ val F1 76.68 低于 (b) 的 77.12、train@1 已 95.15，过拟合弃用（目录 resnet18_cn116_f101n_hybrid_e10）。
- 对照（单视角；scripts/eval_wide_candidate.py 同一套温度缩放）：官方 test 116 路 Top-1 现役 **80.58** / (a) 79.36 / (b) 79.46；macro-F1 80.77 / 80.12 / 80.30；ECE 1.84 / 1.36 / 1.44；Food-101 分组 80.40 / 79.11 / 79.21；中餐 15 类 88.99 / 91.01 / **91.19**；20 类协议 test（限定 20 类）93.82 / **94.60** / 94.24；食堂退化照片（116 路全开）**95.50** / 90.20 / 89.60；100 张真实食堂照（限定 20 类）89.0 / 94.0 / **95.0**、116 路全开 71.0 / 74.0 / 73.0。现役这一列复算出的数与历史 results.json、wide_real.json、wide_domain.json 完全吻合，说明评测口径可信。
- 结论：**现役 resnet18_food101_cn116/best.pt 不动**（DEFAULT_WIDE_CKPT 未改）。理由：① f101n 只认识那 20 道菜，(a) 等于让另外 96 个 Food-101 类从头学，而现役宽头是 101 类 Food-101 头热启动的；② 把主干单独隔离后（b）f101n 主干本身也不占优，食堂退化照片 116 路全开 −5.9 pt，正是页面最常出错的那一格（脏一点/糊一点的西餐照被拽进中餐类）；③ 真实照 +6 pt 是限定 20 类口径、n=100，±4 pt 不足以下注；④ 中餐 15 类 +2 pt 是真的，真要吃得只在中餐子集上动手，而不是整套 116 路一起换。
- 顺手修掉一个真 bug：`--init` 原来按**位置**把前 20 行搬进 116 行头，而 `WIDE_CLASS_NAMES[:20]` 是字母序、`CLASS_NAMES` 是菜单序，整排错位。现在 scripts/train_wide.py 的 warm_start() 按类名落位，并支持 `--init a.pt,b.pt@head`（逗号分隔按顺序加载，`@head` 只搬分类头），config.json 的 warm_start 记成列表。
- 新工具：scripts/eval_wide_candidate.py（三视图 + 温度，报 top1_restricted / top5_restricted / top1_full116，test 段分 food101 与 chinese 两组；--skip-tta 省内存）、scripts/compare_wide_backbones.py（合成 results/tables/wide_backbone_compare.json 与 markdown 表）；产物 results/tables/wide_candidate_{deployed,f101n,hybrid}.json。
- tests/test_warm_start.py 4 个用例（按类名落位、head_only 不动主干、后一份覆盖头、未知源类跳过），全量 **78 passed**。
- 文档：README 新增 §5.5.1「宽头要不要也跟着换主干：一次否定的实验」（三种配方 / 12 行对照表 / 4 条理由 / 复现命令 / 先接电源的注），§5.5 命令块与 §1 目录树补两个脚本。
- 环境坑（新增）：笔记本用**电池**时 GPU 被功耗墙压到 19 W、SM 利用率 15%，一个 epoch 从 235 s 变成 25 分钟还没跑完，还会报 `OSError: [WinError 1455] 页面文件太小 … cufft64_11.dll`；接上电源后 99% / 49 W / 235–360 s/epoch 正常。commit charge（C 2 GB + D 16 GB pagefile）打满时，三视图 TTA 阶段报 `OpenBLAS error: Memory allocation still failed after 10 retries` → 训练用 --workers 2、评测加 --skip-tta。

**最新（2026-11-18，第五轮）：食物门控接进「116 类」与「混合餐盘」两个标签**
- 起因：门控此前只在单菜 20 类分支生效（scope_of 里写着 `not wide and not cn`），宽头与托盘两个标签对菜单牌/餐巾纸照样给菜名，各放过 70/123 张真负样本。
- 为什么零成本：门控读的是窄主干（20 类）的池化特征，而这两个标签本来就要跑一次窄主干——宽头为了 0.20 的后验融合（analyse_wide 内部调 _view_probs），托盘为了算稳健分数（_packaging_scope → analyse_full）——所以只是把已经算出来的 frames 传给 scope_of。
- 代码（src/foodcls/app.py）：analyse_wide(img, want_feats=False) 在 `alpha > 0 or want_feats` 时一次前向同时拿 p_narrow 与 frames，want_feats 时返回 (views, fused, frames)；新增 _food_prob(frames)（gate 或 frames 为 None 返回 None，否则 gate.prob(frames[0])）；scope_of 的门控条件与 scope["food_prob"] 写入条件都去掉 `not wide`；单菜两个端点改用 _food_prob；宽头两个端点传 food_prob=_food_prob(frames)；_packaging_scope 也传；mixed_payload 在 scope["not_food"] 时把 parts 清空、整盘热量归零，文案改成「这张照片里没找到菜：门控认为画面是菜单牌、饮料杯、包装袋或空盘一类的场景……」。
- 端到端（results/_sweep_wide_mixed_gate.py，走 HTTP，123 张真负样本 / 100 张真实食堂照）：116 类负样本 70→**8**、真实照 90→89；混合餐盘 70→**3**、真实照 89→88。代价是同一张 canteen_real/french_fries/002.jpg（p_food 0.15）在三个标签一起被拒。
- 漏网（宽头 8 / 托盘 3）p_food 在 0.28–0.80：饮料杯、甜品柜、包装食品，和单菜模式那 2 张同类，调阈值分不开，要补负样本。
- tests/test_food_gate_tabs.py 新增 7 个用例（无 frames/无门控为 None、读第一帧、宽头低 p_food 否决且带 food_prob/food_threshold、宽头高 p_food 保留、无门控时宽头行为不变、托盘 not_food 清空 parts 且热量 0、有菜时 parts 保留）；全量 74 passed。
- 文档：README §5.4.1 加「三个模式共用同一道门」小节 + 三行对照表，§6「没菜的照片」补一句两个标签同样生效。

**最新（2026-11-17，第四轮）：部署主干换成 Food-101N，食物门控与包装头真正生效**
- 起因：食物门控（foodgate）与包装否决头（packaging）的权重是在 **resnet18_last_stage_aug_f101n** 的 512 维池化特征上拟合的，而线上 DEFAULT_CKPT 一直指向旧的 resnet18_last_stage_aug，两个 json 又不进分发包——等于两个头全关着，端到端 123 张真负样本被放过 66 张。
- 代码：src/foodcls/app.py 的 DEFAULT_CKPT 改为 results/runs/resnet18_last_stage_aug_f101n/best.pt（顶部注释写明「换主干必须同时换 FOODCLS_GATE / FOODCLS_PACK，否则两个头静默失效」）；新增 GATE_HOME 常量，两条启动告警里带上「this backbone's gate pair lives in ...」；/api/health 新增 checkpoint 字段（= CKPT.parent.name），一眼看出线上跑的是哪个 run。路径同步改成 f101n：src/foodcls/predict.py、scripts/eval_real_photos.py、scripts/start_demo.ps1、scripts/start_public.ps1、scripts/demo_screenshot.ps1、docs/复现路径.md。
- 顺手修的陈旧默认值：start_demo.ps1 / start_public.ps1 的 MixedCkpt 指到 40 类 resnet18_multilabel_plate40，WideCkpt 指到 resnet18_food101_cn116。
- 打包：scripts/package_demo.ps1 的 mainRunName 改为 f101n，best.pt 旁边按 `"calibration.json","foodgate.json","packaging.json"` 逐个拷并打印 bundled；**旧 Food-101 主干不再进包**（打包错主干 + 这两个 json 比两个都不打更糟）。dist/FoodDemo.zip 168.9 MB / 278 项，含 4 份 best.pt（cn241_21、resnet18_food101_cn116、resnet18_last_stage_aug_f101n、resnet18_multilabel_plate40）+ f101n 的 foodgate.json / packaging.json + 3 份 calibration.json + results/tables/domain_head.json，断言「无 resnet18_last_stage_aug/best.pt」通过。
- 端到端实测（results/_api_sweep_port.py 走 HTTP，123 张真负样本 = 138 张里 v1 误标的 15 张已剔除）：旧主干无门控 66/123、旧主干 + 门控 43/123、新主干无门控 57/123、**新主干 + 两个门控 2/123**；真实菜保留 95/100 不变，真实菜 top-1 91.0% → 95.0%。分发包解到 dist/FoodDemo 在 8002 实跑同一批图，数字与源码树一致（2/123、95/100）。
- 门控自身的诚实口径（results/tables/gate_oof.json，按负样本类别留一法）：AUC 均值 0.959（min 0.929 hand / max 0.997 trash_bin），OOF 负样本 vs 100 张真实菜 AUC 0.954；只开门控 t=0.20 拒 92/131、真实菜留 96/100；robust 单用只拒 64/131；合并规则拒 116/131（88.5%）。
- 文档：README 新增 §5.4.1「先问这张照片里有菜吗：食物门控」（数据 / 留一法 / 操作点 / 四行端到端对照表 / 剩余 2 张漏网 / 复现），§5.9 补「包装头也绑在 f101n 特征上」，§5.10 门控区间改成 98.5% [94.6, 99.6] 与 95.0% [88.8, 97.8]（并说明两区间现在有重叠），§6「没菜的照片」与 §6.1 分包描述同步，§6 环境变量补 FOODCLS_GATE / FOODCLS_PACK。

**再上一轮（2026-11-17，第三轮）：混合餐盘从 20 类扩到 40 类（20 西餐 + 20 食堂）**
- 代码：新增 src/foodcls/plate_classes.py（40 类固定顺序 + 中餐热量/份量/中文名）；mixed.py 的 pair_indices / build_eval_set / detect_parts / plate_totals 全部接受 class_names 与三张表（旧 20 类权重照旧可跑）；app.py 的 _mixed_tables() 按 ckpt 里的 class_names 选表、形状不匹配直接拒绝加载，mixed_payload 给每部分加 cuisine，/api/mixed/total 用同一套表，health 加 mixed_classes / mixed_canteen_classes。
- 数据/训练：scripts/train_mixed.py --classes plate 把 cn241_21/train 的 20 道 16,717 张接到西餐 20 个单元之后（「其它中餐」桶不进拼盘），训练池 28,717；从 20 类 resnet18_multilabel_aug/best.pt 热启动，fc 前 20 行搬进 40 行头；10 epoch、batch 64、--workers 4、约 160 s/epoch，27 分钟。val 1,200 盘（西 600 + 中 600，种子 1234 / 4321）。
- 训练结果（best epoch 10）：val plateF1 54.54（P 61.92 / R 48.73 / exact 10.92），逐类阈值 55.47；分菜 F1 西餐 54.80 / 食堂 56.12 / 真实照拼盘 44.00。
- 评估（scripts/eval_mixed_plate.py，600 西 + 600 中）：西餐盘 P 61.06 / R 47.09 / F1 53.17 / exact 10.50 / parts 1.85；食堂盘 62.75 / 50.38 / 55.89 / 11.33 / 1.92；detect_parts 口径 exact 8.17% / 8.50%、empty 0.7% / 0.0%；真实食堂照（16 道西餐实拍 100 张）单图 top-1 70.00%、食堂 test 单图 top-1 81.80%。结果 results/tables/mixed_plate40.json + results/figures/mixed_plate40.png。
- 对照旧 20 类（results/tables/mixed.json）：同一批 600 个西餐盘 F1 55.80→53.17，precision 60.85→61.06（不变），recall 51.53→47.09，parts 2.04→1.85；换来的是一张食堂托盘从 0 到 55.89。
- **修掉一个让训练指标失真的 bug**：mixed.py 的 build_eval_set 先把标签映射到 20..39 再拿去筛图，永远筛不到，回退成 samples[0]，于是所有食堂评估盘都是同一张图。修前同一权重中餐 f1 0.077 / 修后 0.550。复现训练前必须用修好的版本。
- 接入：DEFAULT_MIXED_CKPT 改为 results/runs/resnet18_multilabel_plate40/best.pt；17 张示例盘烘焙进 data/splits/mixed（10 西餐 + 7 食堂/中西），labels.json 带 cuisine，前端缩略图标注「食堂」「中西」。
- 已知边界：真实照拼盘 44.0% F1 / 6.3% 整盘正确，远低于合成盘 55.9%，是最大 gap；小块贴片仍漏（mix_01 薯条+鸡翅，新旧模型鸡翅都 0.02 上下）；17 张示例整盘完全正确的只有 1 张；常多报 waffles / sushi / boiled_chicken。

**再上一轮（2026-11-17，第二轮）：域判别头，先问「这是不是食堂菜」**
- 做法：不训第二个网络，用已部署 21 路主干的 512 维 avgpool 特征拟合逻辑回归（标准化 + balanced，C 扫 0.003–3，选中 0.1）；产物 results/tables/domain_head.json（约 10 KB：512 权重 + mean/scale + threshold），推理只多一次点积。
- 特征：scripts/extract_domain_features.py --views 1 → results/tables/domain_feats.npz，37,550 张（cn_tr 12,000 / cn_va 2,214 / cn_te 3,858 / cn_ood 232 / f101_tr 12,000 / f101_va 2,000 / f101_te 5,000 / real 100 / mixed_real 8 / neg 138），84 张/秒约 8 分钟。
- 阈值：中文 val 分数 5% 分位 = 0.2554（与 0.32 / 0.18 / 0.3445 同一误报预算）；val AUC 0.974，该阈值保留 95.0% 中餐、拒 85.1% 西餐。单头：cn_te 91.3% / f101_te 14.4% / real 34.0% / cn_ood 79.7%。
- 接入（src/foodcls/app.py）：DOMAIN_HEAD_PATH、DOMAIN_THRESHOLD_OVERRIDE、DOMAIN_ZH、load_domain_head()（lifespan 里在 load_cn_model() 之后）、_domain_prob(frames)、scope_of(cn_domain_prob=...)、scope["domain"]、文案分支（在桶文案之前）；payload(cn_frames=...)，两个 cn 端点传 frames；health 加 domain 字段。
- 效果（仍被接受）：in 2,462 张 91.3→89.6% / out_cn 360 张 24.2→20.8% / ood 232 张 32.3→31.5% / 非中餐 808 张 20.4→9.7% / 真实西餐 100 张 21.0→13.0%。真实照分菜：披萨/汉堡/蛋糕/薯条/热狗/冰淇淋/千层面/松饼/华夫饼全 0，鸡翅 75%、饺子 30%。
- 阈值不往右调（敏感度表见 README §5.7.2）：0.40 时 in 87.7% / real 11.0%，清单内每让 1 pt 非中餐只再少约 0.6 pt。
- 脚本：scripts/eval_domain_gate.py（完整决策链跑五集，每张分数落 results/tables/_domain_gate_<tag>.npz）、scripts/pick_domain_threshold.py（离线重扫阈值 → domain_head_choice.json）、scripts/fit_domain_head.py（拟合 + 选 C + 阈值）。
- tests/test_domain_gate.py 9 个用例：sigmoid 方向、多视图先平均、高 prob 保留、低 prob 否决且文案互斥、域文案压过桶文案、不能救回弱图、payload 用同一份 frames、head 为 None 时行为不变。

**上一轮（2026-11-17）：食堂头 20 类 → 21 类，让模型能说「这是别的中餐」**
- 数据：data/splits/cn241_21（train 18,817 / val 2,214 / test 3,858），其中 other_cn（175 个类、每类≤12 张）train 2,100 / val 350 / test 1,396；另留 29 类 232 张在 data/splits/cn241_21_ood 当「没见过的清单外中餐」。生成脚本 scripts/prepare_cn241_other.py，类别表 results/tables/cn241_21_classes.json。
- 训练：8 epoch、batch 64、--workers 0，约 45 分钟（340–380 s/epoch）；best epoch 7，val 81.89%，test top-1 75.40% / top-5 97.49%，ECE 5.36%，T=0.827；日志 results/_train21.log，结果 results/tables/cn241_21.json。
- 规则升级（src/foodcls/app.py）：门控分数改为每视图 p20/(1−p_other) 的最差视图（rob20r），阈值 CN_SCOPE_THRESHOLD_21=0.4088（验证集 5% 分位）；桶闸 p(other)≥CN_OTHER_THRESHOLD(0.40) 或桶直接夺冠即判「不在清单里」；13 类宽头 veto 不变（veto 用的是宽头原始后验）。
- 效果（仍被接受的比例，越低越好）：清单内 91.3%（20 类 + veto 时 94.4%）/ 清单外中餐 360 张 24.2%（原 40.0%）/ 其它中餐 808 张 20.4%（原 52.2%）/ 没见过的中餐 232 张 32.3% / 真实西餐照 100 张 21.0%（原 44.0%）。
- 仍漏（本质边界）：饺子 66.7%、汤包 54.2% → 包子；回锅肉 79.2% → 农家小炒肉；糖醋里脊 91.7% → 糖醋排骨（本来就是同一道菜）。
- 服务在跑：http://127.0.0.1:8000（后台 job **pwsh-04ba4933e39240e0**，日志 results/_server.log）。health 实测：checkpoint=resnet18_last_stage_aug_f101n / food_gate{enabled:true,0.2} / packaging_head{enabled:true,0.8} / temperature 0.7364 / mixed_classes 40 / cn_classes 20 / **cn_threshold 0.4088** / cn_other 0.40 / **domain 0.3524** / **cn_temperature 0.7783** / wide 116。宽头权重仍是 resnet18_food101_cn116（第六轮否掉了换主干）。cn 冒烟：/api/cn/predict_sample?name=hot_sour_potato__0000.jpg → in_scope=true、domain 0.9683、other 0.0724、robust 0.9651。

## 2. 待办清单（按建议顺序）
1. `21 类含「其它中餐」重训` **已完成 2026-11-17**（见 §1；README §5.7.1 有完整记录）。
2. `241 类预训练` **已完成 2026-11-19 并上线**（见 §1 第七轮与 README §5.7.3）：21 路 test 75.40% → 79.83%。**未做**：弱类的色温/亮度/容器增广（241 类预训练已经把弱类从 58–64% 拉回 71–83%，增广是否还有增量未验证）。
3. `中餐-西餐域分类头` **已完成 2026-11-17**（见 §1 与 README §5.7.2）：真实西餐照误接受 21.0%→13.0%，清单内 91.3%→89.6%。**未做**：三套门控统一 / 按域概率自动切标签——现在仍要手动点标签。
4. **托盘多菜扩展 + 反馈闭环**：反馈闭环**已修好（2026-11-17）**（食堂 slug 校验 / cn 画廊解析 / mode=cn 白名单三处 bug）；混合餐盘(②)**已扩到 40 类（20 西餐 + 20 食堂）**并在 8000 端口上线（见 §1 最新）。宽头/托盘门控**已接（2026-11-18，见 §1 第五轮）**。**未做**：真实托盘照的反馈→再训练闭环（labels.csv 至今 0 条）、UI「一步纠正」只在 top-1 < 0.55 或拒识时出现、一顿饭的份量先验（米饭按整碗算）没有建模。
5. **卡路里份量回归**：现在固定份量先验 ±15%，真实差异 ±50%。
6. **外部测试集**：test 2,462 张全来自 CNFOOD 官方 val 同分布，79.83%（21 路）/ 91.66%（20 路单视图，六视图 TTA 93.4%）偏乐观；用 ChineseFoodNet 对得上的几道做外部测试。
7. **部署**：蒸馏 MobileNetV3 + int8（约 45 MB）适合端侧；服务需守护进程。
8. `重新打包` **已完成 2026-11-19（第七轮重打）**：dist/FoodDemo.zip 168.9 MB / 278 项，含四份权重（单菜 f101n / 40 类餐盘 plate40 / 116 类 / 食堂 21 路 **cn241_21_pre**）+ f101n 的 foodgate.json 与 packaging.json + 4 份 calibration.json + 新版 results/tables/domain_head.json（阈值 0.3524）+ 混合餐盘示例 + 四套示例图；包内无 cn241_full 权重、**无旧 resnet18_last_stage_aug 主干、无第一版 cn241_21**。已核对 zip 条目。
9. `宽头从 f101n 重训` **已试并否掉 2026-11-18**（见 §1 第六轮与 README §5.5.1）：三种配方都略逊于现役，保持 resnet18_food101_cn116/best.pt；这一项留下的是 eval_wide_candidate.py / compare_wide_backbones.py 与按类名热启动。

## 3. 目录结构与关键文件
E:\项目作业\food_project\
  README.md                 # 约 85 KB，项目文档（§1 目录/§3 数据/§4 训练/§5 结果/§6 网页与打包/§9 许可）；§5.3 混合餐盘 40 类、§5.4.1 食物门控、§5.5.1 宽头换主干实验、§5.7 食堂 20 类、§5.7.1 「其它中餐」21 类（第一版）、§5.7.2 域判别头（第一版）、§5.7.3 241 类预训练主干（现行）
  NOTICE                    # 数据来源与许可声明（仓库不分发任何图片）
  HANDOFF.md                # 本文件
  src\foodcls\              # 应用代码包
    app.py                   # FastAPI 主应用：payload/scope_of/cn_veto/cn_other/domain probe + /api/* 端点
    classes.py               # 20 类西餐 CLASS_SPEC
    classes_wide.py          # 116 类宽模型 WIDE_SPEC
    classes_cn.py            # 20 道食堂菜 CN_*（21 路里第 21 类叫 other_cn）
    plate_classes.py         # 混合餐盘 40 类顺序表：前 20 西餐、后 20 食堂 + 热量/份量/中文名
    models.py                # build_model(arch, n_cls)
    calorie.py               # topk_with_calories / PORTION_LABELS
    foodgate.py packaging_head.py brands.py data.py utils.py
    mixed.py                 # 混合餐盘：合成多标签样本（20/40 类通用）、detect_parts、plate_totals
  scripts\                   # 数据/训练/评估/打包脚本
    prepare_cn241.py prepare_cn241_other.py train_cn241.py eval_cn_scope.py eval_cn_domain.py
    eval_cn_crosscheck.py eval_cn_other.py eval_cn_other_extra.py search_cn_other_rule.py
    eval_gap_cn241.py eval_cn_confusions.py render_cn241_report.py
    extract_domain_features.py fit_domain_head.py eval_domain_gate.py pick_domain_threshold.py  # 域判别头
    package_demo.ps1         # 打包 -> dist/FoodDemo.zip（4 份 best.pt + 每类 2 张样例）
    train_mixed.py make_mixed_samples.py eval_mixed_plate.py   # 混合餐盘训练 / 示例图 / 40 类评估
    train_wide.py eval_wide_candidate.py compare_wide_backbones.py   # 116 类训练 / 候选评测 / 对照表
  tests\test_cn_other.py     # 11 个用例：桶只否决不加分、桶不进热量表、重算门控、端点字段
  tests\test_domain_gate.py  # 9 个用例：域头 sigmoid/平均/否决/文案优先级/缺省
  tests\test_mixed_plate.py  # 9 个用例：20/40 类表切换、cuisine/热量/note、health 字段
  tests\test_food_gate_tabs.py # 7 个用例：门控进宽头/托盘两个标签（否决、清空 parts、无门控不变）
  tests\test_warm_start.py # 4 个用例：按类名热启动、head_only、覆盖顺序、未知源类
  results\
    runs\<run>\best.pt + calibration.json + config.json + history.csv + results.json
    tables\*.json            # cn_other.json / cn_veto13.json / cn241_21.json / domain_head.json / domain_gate.json / domain_head_choice.json 等
    figures\demo_cn.png      # 食堂模式截图
  data\
    splits\cn241_full\{train,val,test}\   # 20 道食堂菜 21,043 张（旧）
    splits\cn241_21\{train,val,test}\     # 21 路：20 道 21,043 + other_cn 3,846（硬链接）
    splits\cn241_21_ood\                     # 留出 29 类 232 张（清单外中餐测试）
    splits\canteen_real\    # 100 张真实食堂照（分类子目录）
    splits\feedback\labels.csv  # 反馈闭环（至今空）

## 4. 数据与许可（详见 NOTICE）
- **Food-101**：HF ethz/food101 镜像，data/raw 20,000 张。许可 ETH 数据集。
- **Food-101N**（噪声标注 310,009 张）：Kaggle kuanghueilee/food-101n；本项目用其中 20 类 69,512 张（去重版 69,972）。论文 CleanNet arXiv 1711.07131。
- **16 道中餐**：Kaggle patzer0/16-famous-chinese-dishes（494 MB，带 YOLO 框），并入 data/wide 共 207,792 张。
- **CNFOOD-241**（241 类中餐 191,811 张）：Mendeley fspyss5zbb（train600x600.zip 9.3 GB + val600x600.zip 1.15 GB）；本项目取 20 道 21,043 张 + 「其它中餐」桶（175 类，train 2,100 / val 350 / test 1,396），剩余 29 类留出做清单外测试。**许可 CC BY-NC 3.0，部分图片源自 ChineseFoodNet，仅限非商用**。方法论文 PLOS ONE doi 10.1371/journal.pone.0358248。
- **麦当劳营养表**：仅作卡路里参考。

## 5. 关键常量与规则（改动前先读 app.py 顶部注释）
- 门控规则（三头一致）：六视图 TTA，报告融合后验；决策用前三视图 worst-view 分数（robust >= threshold）。镜像视图不参与门控。
- **主干绑定**：DEFAULT_CKPT=results/runs/resnet18_last_stage_aug_f101n/best.pt；FOODGATE_PATH / PACKAGING_PATH 默认 = CKPT.parent/foodgate.json、CKPT.parent/packaging.json（env FOODCLS_GATE / FOODCLS_PACK）。两个头是在 f101n 的 512 维池化特征上拟合的，换主干必须同时换这两个文件，否则 /api/health 的 food_gate.enabled / packaging_head.enabled 变 false（文件不在）或静默失准（文件在但主干不对）。
- 21 路食堂头的 robust 是**扣桶**版本：每视图先 p_dish/(1−p_other) 再取 max_c，最后取三视图最小值（app.scope_of 里 cn_other_prob 非空时生效）。
- SCOPE_THRESHOLD=0.32（20 类）/ FOODGATE_THRESHOLD=0.20（食物门控，文件里的 threshold 优先）/ PACKAGING_THRESHOLD=0.80（包装否决）/ CN_SCOPE_THRESHOLD=0.40（旧 20 道版本，保留兼容）/ **CN_SCOPE_THRESHOLD_21=0.4088**（21 路，=验证集 5% 分位，env FOODCLS_CN_SCOPE_21）/ CN_OTHER_THRESHOLD=0.40（桶闸，env FOODCLS_CN_OTHER）/ WIDE_SCOPE_THRESHOLD（116 类）。
- veto：CN_VETO_CLASSES=13 元组（mapo_tofu, kung_pao_chicken, boiled_fish_sichuan, fish_with_pickled_cabbage, west_lake_vinegar_fish, steamed_sea_bass, peking_duck, soup_dumplings, dumplings, spring_rolls, fried_rice, ramen, braised_pork_meatballs）；CN_VETO_THRESHOLD=0.50、CN_VETO_MARGIN=0.02。刻意排除 sweet_and_sour_pork（=20 类同名糖醋里脊）与 twice_cooked_pork（=与农家小炒肉同盘）。
- cn_veto(img) 用宽头**原始**后验（_view_probs，不走 analyse_wide 的融合）；返回 {class, zh, prob, views}。
- other_cn 桶只做否决、不加分：payload() 截断前取 probs[20]，probs 截成前 20 路；桶没有中文热计量，绝不能进 topk_with_calories。closest 仍从前 20 路里取。
- 域判别头（纯否决）：DOMAIN_HEAD_PATH=results/tables/domain_head.json（env FOODCLS_DOMAIN_HEAD）、DOMAIN_THRESHOLD_OVERRIDE（env FOODCLS_DOMAIN_THRESHOLD，默认 0 = 用文件里的 0.3524）；`_domain_prob` 把三视图特征先 mean 再标准化点积，`p < threshold` 即 domain_hit。域头不存在时打印一行并退回「只有门控 + 桶」。
- 混合餐盘：MIXED_CKPT 默认 results/runs/resnet18_multilabel_plate40/best.pt（env FOODCLS_MIXED_CKPT）；_mixed_tables() 只接受「恰好 20 类 == CLASS_NAMES」或「恰好 40 类且前 20 与 CLASS_NAMES 一致」的权重，其它形状 RuntimeError 拒绝加载；每部分 cuisine 由 slug 是否在 CN_CLASS_NAMES 决定；/api/mixed/total 也只接受这 40 个 slug。
- 环境变量：FOODCLS_CKPT / FOODCLS_MIXED_CKPT / FOODCLS_WIDE_CKPT / FOODCLS_CN_CKPT / FOODCLS_CN_OTHER / FOODCLS_CN_SCOPE_21 / FOODCLS_DOMAIN_HEAD / FOODCLS_DOMAIN_THRESHOLD / FOODCLS_GATE / FOODCLS_PACK。

## 6. 模型成绩（权威数字）
- 20 类西餐（现行 f101n 主干）：单视图 test 91.66% / 代理域 71.60% / 真实照片 91.0%；六视图 TTA test 93.4% / 代理域 73.0% / 真实照片 95.0%（旧 Food-101 主干 90.54 / 66.00 / 85.0）。README 的 87.73% 是早期单视图协议，口径不同。
- **食物门控（现行）**：留一法 AUC 0.959（min 0.929 / max 0.997），OOF vs 真实菜 0.954；t=0.20 单独拒 92/131、真实菜留 96/100；与 robust<0.32 合并拒 116/131（88.5%）。端到端（/api/predict，123 张真负样本）**2/123**（旧主干无门控 66/123），真实菜 95/100、top-1 95.0%。
- 116 类宽模型：T=0.819，fuse 0.20；对 15 道中餐 top-1 89.7%。
- 食堂 20 道（旧）：val 88.25%、test top-1 87.73%/top-5 98.38%、ECE 2.36%、T=0.7256；弱类 农家小炒肉 71.9%、糖醋排骨 72.5%、白斩鸡 76.5%（全库仅 248 张）、黄焖鸡 77.1%；强类 干煸豆角 98.2%、酸辣土豆丝/西红柿炒鸡蛋 96.7%。
- **食堂 21 路（第一版，第七轮前的数字）**：best epoch 7，val 81.89%、test top-1 75.40%/top-5 97.49%、ECE 5.36%、T=0.827；清单内 20 类单视图平均 83.66%（20 路时 87.52%），other_cn 召回 59.2%。掉得最多：白斩鸡 58.8%、糖醋排骨 64.1%、青椒肉丝 70.2%、木须肉 83.5%。
- **21 路门控对照**（仍被接受）：in 91.3% / out_cn 24.2% / other 808 张 20.4% / ood 232 张 32.3% / real 21.0%；仅门控（无桶）时 in 94.4 / 35.3 / 46.7 / 55.2 / 42.0；20 路 + 13 类 veto：in 94.4 / out_cn 40.0 / other 52.2 / real 44.0。
- **域判别头（现行）**：val AUC 0.9737、阈值 0.2554；单独用 cn_te 91.3% / f101_te 14.4% / real 34.0% / cn_ood 79.7%。进完整决策链后：in 89.6% / out_cn 20.8% / ood 31.5% / 非中餐 9.7% / real 13.0%（域头关掉时 91.3 / 24.2 / 32.3 / 20.4 / 21.0）。
- **混合餐盘 40 类（现行）**：val plateF1 54.54（P 61.92 / R 48.73 / exact 10.92），逐类阈值 55.47；西餐盘 P 61.06 / R 47.09 / F1 53.17 / exact 10.50，食堂盘 62.75 / 50.38 / 55.89 / 11.33；detect_parts exact 8.17% / 8.50%；真实食堂照单图 top-1 70.00%、食堂 test 81.80%。旧 20 类同一批西餐盘 F1 55.80（parts 2.04）。
- 分菜接受率（21 路）：麻婆豆腐 8.3%、宫保鸡丁 8.3%、北京烤鸭/西湖醋鱼/清蒸鲈鱼/春卷/炒饭 0%、酸菜鱼 4.2%、拉面 12.5%、狮子头 12.5%、水煮鱼 25%、汤包 54.2%、饺子 66.7%、回锅肉 79.2%、糖醋里脊 91.7%。

## 7. 运行 / 复现命令
- **启动服务**（后台）：$env:PYTHONPATH='E:\项目作业\food_project\src'; & 'E:\项目作业\.venv\Scripts\python.exe' -m uvicorn foodcls.app:app --host 127.0.0.1 --port 8000（默认主干 f101n，两个门控从 run 目录自动加载；启动日志应有 temperature / food gate / packaging head 三行）
- **健康检查**：curl.exe -s http://127.0.0.1:8000/api/health（含 checkpoint=resnet18_last_stage_aug_f101n、food_gate{enabled,0.2}、packaging_head{enabled,0.8}、cn_other{enabled,threshold,gate_threshold}、cn_veto.enabled、cn_threshold）。**不要用 Invoke-WebRequest**（本机报「Windows PowerShell 处于非交互模式」）。
- **食堂模式测试**：GET /api/cn/predict_sample?name=tomato_egg__0000.jpg；POST /api/cn/predict（multipart file）。响应 scope.{in_scope,top1_prob,robust_prob,threshold,closest,label,veto,other{fired,prob}} + top3[]。
- **21 路评估**：python scripts/eval_cn_other.py（五集，~10 分钟）→ results/tables/cn_other.json；python scripts/eval_cn_other_extra.py（扣桶分数落盘）；python scripts/search_cn_other_rule.py（离线搜规则，打印对照表）。
- **域判别头**：python scripts/extract_domain_features.py --views 1（约 8 分钟）→ python scripts/fit_domain_head.py --mode mean → python scripts/eval_domain_gate.py（五集约 9 分钟）→ python scripts/pick_domain_threshold.py（离线扫阈值）。
- **训练食堂头**：python scripts/prepare_cn241_other.py 然后 python scripts/train_cn241.py --mode finetune --data-root data/splits/cn241_21 --classes results/tables/cn241_21_classes.json --out results/tables/cn241_21.json --save-dir results/runs/cn241_21 --epochs 8 --workers 0。
- **混合餐盘 40 类**：python scripts/train_mixed.py --classes plate --epochs 10 --n-train 24000 --n-val 600 --n-canteen 300 --n-real 80 --workers 4 --init-ckpt results/runs/resnet18_multilabel_aug/best.pt --out results/runs/resnet18_multilabel_plate40（混合训练 --workers 4 可用，约 27 分钟）；评估 python scripts/eval_mixed_plate.py（约 3 分钟）→ results/tables/mixed_plate40.json；示例 python scripts/make_mixed_samples.py。
- **测试**：python -m pytest tests -q（当前 78 个用例，约 7 秒；含 tests/test_cn_other.py 11 个、test_domain_gate.py 9 个、test_mixed_plate.py 9 个、test_food_gate_tabs.py 7 个、test_warm_start.py 4 个）
- **宽头候选评测**：python scripts/eval_wide_candidate.py --ckpt results/runs/<run>/best.pt --skip-tta --out results/tables/wide_candidate_<tag>.json 然后 python scripts/compare_wide_backbones.py（→ results/tables/wide_backbone_compare.json）。**先接电源**：电池下 GPU 被压到 19 W，一个 epoch 跑不完。
- **打包**：powershell -File scripts/package_demo.ps1 → dist/FoodDemo.zip（约 169 MB / 278 项；自动挑 f101n 主干 + foodgate.json + packaging.json、resnet18_multilabel_plate40、cn241_21，缺哪个就回退 / 跳过）。
- **端到端负样本扫描**：起服务后 python results/_api_sweep_port.py 8000 default_f101n（写 results/tables/api_sweep_default_f101n.json），再用 results/_cmp_sweep.py 与历史版本对比（123 张真负样本口径）。

## 8. Windows / 工程环境坑（新对话必读，避免重蹈）
- DSH 环境：文件策略已是 danger-full-access，审批已关闭——**不要请求沙箱升级**（会自动拒绝）。
- 内层 shell 是 **PowerShell 5.1**：.ps1 必须纯 ASCII；语法校验用 -NoProfile + Parser::ParseFile。
- python -c 传中文路径必被 GBK 控制台打断——**一律写 .py 文件再跑**；控制台打印中文会乱码（即使 PYTHONIOENCODING=utf-8），看结果用 read 工具或写 json。
- 训练 **--workers 0**（分类训练 >0 会挂死；混合餐盘训练 --workers 4 反而快，约 160 s/epoch）；GPU 8 GB，eval batch 用 4，别并行两个训练；warm start 到 40 类头时不能 strict 加载（fc 形状不符），要逐张量复制。
- 工作区的 README.md / HANDOFF.md / app.py 都是 **CRLF**（git 的 core.autocrlf=true 在 diff 时归一化，所以换行改动看不出来）；Python 的 read_text() 会把 CRLF 折叠成 LF，改写必须 read_bytes() → decode → split("\r\n") → 写回 "\r\n".join()。多行 old_string 用 edit 会 not found，改用按行处理的 Python 脚本。
- JS 里写 Python/markdown：反引号和反斜杠会打架——把 Markdown 放进模板字符串时用 ` 占位反引号、\ 占位反斜杠，Python 里再 replace；Python 单引号 f-string 嵌在 JS 单引号字符串里会破坏 TS 解析。
- 中文文件名 curl 会失败/乱码——上传测试用 python urllib multipart。
- **门控和主干是绑定的**：foodgate.json / packaging.json 是在 f101n 的池化特征上拟合的，换 FOODCLS_CKPT 必须同时换这两个文件；反过来，打包时也不能只打主干不打 json（旧包就是这么静默失去门控的）。检查方法：/api/health 的 checkpoint 与两个 enabled。
- 服务被 kill 后不自动恢复——需要时手动重启（job 日志 results/_server.log）。
- 训练 21 路比 20 路慢一倍（381 vs 205 s/epoch），原因未查明（数据加载线程自旋），不影响结果。

## 9. 近期已解决（不必再碰）
- 环境故障：workspace-write 下 SetNamedSecurityInfoW failed (Win32 5) → 已切 danger-full-access 解决。
- 第 1 项双头交叉验证上线（README §5.7 有说明）。
- 第 2 项 21 类「其它中餐」重训 + 门控重写 + 服务切换 + README §5.7.1/§6 文档（2026-11-17）。
- 域判别头（第 3 项）上线（2026-11-17，README §5.7.2）。
- dist 包重打：cn241_21 权重 + domain_head.json（2026-11-17）。
- 反馈闭环三处 bug 修好：食堂 slug 校验、cn 画廊解析、mode=cn 白名单（2026-11-17）。
- 混合餐盘扩到 40 类（20 西餐 + 20 食堂）+ build_eval_set 标签映射 bug 修复（2026-11-17，README §5.3）。
- 部署主干换成 f101n + 食物门控/包装头真正生效 + 分发包补两个 json（2026-11-17，README §5.4.1）：负样本 66/123 → 2/123，真实菜 top-1 91.0% → 95.0%。
- 食物门控接进宽头（116 类）与混合餐盘两个标签（2026-11-18，README §5.4.1）：负样本 70/123 → 8/123 与 3/123，真实照各掉 1 张（同一张 french_fries/002）。
- 宽头换 f101n 主干的 A/B（2026-11-18，README §5.5.1）：三种配方都略逊，保持现役 116 类权重；顺带修了 `--init` 按位置搬 20 行头的错位 bug（tests/test_warm_start.py 钉住）。

## 10. 下一步行动建议
部署侧这一轮把「没菜的照片」在四个标签里都压住了：单菜 2/123、116 类 8/123、托盘 3/123（真实照 95 / 89 / 88 张）。下一步建议：① §2 第 2 项 241 类预训练（+1~2 pt，约 1.5 小时，收益确定）；② 补漏网的饮料杯 / 甜品柜 / 包装食品负样本（宽头 8 张里 p_food 0.28–0.80，调阈值分不开）；③ 用反馈闭环攒真实托盘照再微调餐盘头（44.0 → ? 是最大 gap，但要有真实数据）；④ 三套门控统一 + 按域概率自动切标签（新设计，先想清楚误切代价）；⑤ 食堂模式阈值偏严（真实照只留 13/100），可单独再评估。任何改动前先 curl 一次 /api/health 确认 checkpoint 与两个 enabled。⑥ 宽头换主干已试过并否掉（§1 第六轮），想再吃中餐那 2 pt 应只在中餐子集上动手。

## 11. 2026-11-19 第八轮：域头放宽门控 + 外部集核查
- 新增 CN_SCOPE_TRUST（FOODCLS_CN_TRUST=0.90:0.36）：域头 ≥ 0.90 时门控 0.4088→0.36。调参只在 cn241_full/val 上、test 报数：清单内 88.9→90.3（val 90.8→92.0），代价 ood 22.8→23.7、real 12.0→13.0、accepted top1 93.8→93.3。新增 2 个单测（tests/test_domain_gate.py 共 11 个）。
- eval_domain_gate.py 增 val 集与 veto/other_top 字段（旧 npz 缺这两个字段，离线重扫与线上差 0.7 pt）。
- 16chinese 外部核查：与 20 道只有糖醋里脊 1 类重合；md5 + dHash 去重后 392 张，Top-1 88.52%、接受率 92.09%、被接受照片 Top-1 90.58%。新脚本 eval_external_cn.py + 指纹 _fingerprint_cn241_21.json（21,031 张）。
- 教训：16chinese 的 txt 是 Windows 绝对路径，截 .jpg 之后要保留扩展名再拼 images 目录，否则 0 候选。

## 12. 2026-11-19 第九轮：强增广 A/B（否）
- build_transforms 增 crop_scale/jitter/hue/gray_p（默认不变），train_cn241.py --aug strong：裁剪 0.45、jitter 0.5、hue 0.08、10% 灰度。8 epoch 同 init 同日种子：val 87.08→87.13、test 79.83→79.86（+0.03）、top-5 97.64→98.37、ECE 5.11→5.64。
- 分菜：白斩鸡 82.4→79.4、木须肉 90.7→86.6，糖醋里脊 87.8→90.8、青椒肉丝 72.5→74.8、手撕包菜 89.3→91.6，互相抵消。结论：瓶颈是类内差异（切法/配菜/酱色），不是拍照色温；权重未上线（results/runs/cn241_21_strong）。
- 单测：test_contracts 加强增广形状契约（81 passed）。
## 13. 2026-11-19 第十轮：三套门控收口 + 拒识后换标签（上线）
- **收口**：src/foodcls/app.py 新增 _SCOPE_SPECS 一张表（三套 names/zh/threshold/label/tab/examples），scope_of 开头按 mode 查表，判定逻辑一行未动；三个模式的名字/阈值/文案从此只在一处。
- **换标签**：_TAB_ORDER（cn→single,wide；single/wide→cn；tray 不参与，not_food/包装也不参与）、_tab_scope()（在目标标签上跑完整判定链，不是二次意见）、_refusal_reason()（domain/other/veto/weak）、suggest_tab()；payload 在拒识路径带 scope.suggest。前端 index.html 拒识卡片加按钮「换到 X 再试一次」（仅真实上传，点后 setMode + 同一文件重跑）。
- **规则**：只有目标标签自己 in_scope 才给按钮；食堂拒识原因 veto/weak 不给（那张本来就是食堂菜、只是认不出），domain/other 才给。
- **实测**（scripts/eval_tab_route.py，150/150/150/100/150/100 分层抽样，results/tables/tab_route.json）：食堂→(单菜,116 类)：真实西餐 87 拒 / 84 给 / 79 对（94%）；清单内 val 9/4/0、test 9/6/0（误给 10/300，全部答错）；out_cn 113/52、out_other 98/38、out_ood 57/0（外部集类名跨清单不同，这几列不适用）。单菜→食堂：val 36/35（97%）、test 50/47（94%）、out_cn 8/0、真实 0。
- **域概率当开关：否**。被食堂拒掉的 val 照片 p_domain 中位数 0.859、test 0.299、real 0.052，三组重叠；t=0.10 时 val 0/9、real 53/87。改用"为什么拒"之后清单内误给 12→10（val 8→4、test 9→6），西餐少给 1 张（85→84）。
- **延迟**：单次 verdict 均值 cn 67.8 ms / wide 67.4 / single 33.9（最差 320 ms），加在每次拒识上（不是只在点按钮时）。
- **测试**：新增 tests/test_tab_route.py 9 个（refusal reason 顺序、_TAB_ORDER 形状、suggest 门槛与 veto/weak 跳过），全套 90 passed。
- **文档**：README §5.7.5 新增；§5.7 第 484 行"手动切换、不做自动路由"改为指向 5.7.5；HANDOFF 第十轮、§7 地图。
- **教训**：用 read 全文 + write 回写会截断大文件（README 831 行曾被写成 336 行）；改大文档一律用按行处理的 Python 脚本，并先 git checkout 兜底。
## 14. 2026-11-21 第十一轮：类平衡 / focal A/B（否）+ 训练管线三个坑
- **动机**：21 路头最弱类样本很少（boiled_chicken 训练 223 张，多数类 842）。这一轮不动其它超参、只换损失，看能否补弱类。
- **代码**（scripts/train_cn241.py）：新增 FocalLoss(gamma, weight, label_smoothing)；class_weights(dataset, num_classes, cap=4.0, skip=())（反频率、clip 到 [1/cap, cap]、skip 的类钉回 1.0）；CLI 新增 --class-balance {none,weights} / --balance-cap / --balance-skip / --focal-gamma / --debug-every。tests/test_class_balance.py 6 个（γ=0 等价 CrossEntropyLoss、权重生效、focal 压高置信样本、cap、skip）。
- **四个 run**：各 8 epoch、同 init results/runs/cn241_all_pre/best.pt、batch 64、seed 42，只有损失不同。
- **明细**（val 取 best epoch / test 3,858 张；「20 道菜」= 去掉 other_cn 后的 2,462 张）：基线 val 87.08(ep7) / test 79.83 / 菜 87.41 / other_cn 66.5 / top5 97.64 / ECE 5.11 / 宏平均 86.3；bal 86.63(ep8) / 77.66 / **89.24** / 57.2 / 96.35 / 5.88 / **88.0**；focal 86.22(ep7) / 79.78 / 87.86 / 65.5 / **98.65** / **4.72** / 87.0；bal_noother 86.99(ep8) / 79.78 / 88.02 / 65.3 / 97.17 / 4.97 / 87.1。
- **结论**：类权重把菜认准了（白斩鸡 82.4→94.1、糖醋排骨 71.0→77.9、糖醋里脊 87.8→93.1）但把「不是这些菜」认废了（other_cn −9.2，占总 top-1 −2.18，因为兜底类占 test 36%）；把 other_cn 钉 1.0 后兜底类回到 65.3、菜的增益缩到 +0.61、总 −0.05（白干）；focal 只换到校准（top5 +1.01、ECE −0.38，val −0.86）。**三条都不上线**，默认仍是 cn241_21_pre/best.pt。瓶颈确认为类内差异 + other_cn 边界，不在损失函数——与第九轮强增广否掉同一结论。
- **时间黑洞（根因）**：① Windows 下 DataLoader worker 用 sys._base_executable 启动，venv 的 base 是 E:\Python\python.exe（CPU-only torch 2.14.1），子进程 import 错 torch 后**静默死锁**（父等 data、worker 0% CPU、无异常）；解 = $env:PYTHONPATH=<venv>\Lib\site-packages。② torch 默认 24 intra-op 线程空转：10 s 烧 206 CPU 秒、GPU 0–9%；解 = OMP/MKL=1 + workers 4，实测 124 张/s（单进程 51）。③ README 旧复现命令写 --workers 0，照跑慢 2.4 倍（已 7 处改为 4）。④ 电源方案 OEM Silent：CPU 2.2 GHz 无 turbo、GPU P4 / 100 W，epoch 337–438 s 属正常（pre 那轮 228–411 s 同量级）。
- **产物**：results/tables/cn241_21_{bal,focal,bal_noother}.json（权重目录 results/runs/cn241_21_* 被 .gitignore 忽略）；results/_run_bal_suite.ps1 / _run_bal_noother.ps1 / _cmp_bal.py / _cmp_dish.py。文档：README §5.7.6、HANDOFF 第十一轮与 §6 训练坑重写。

## 15. 第十二轮：网图筛选工具与指纹补 test（2026-11-21）

- **动机**：外部测试集只有 16chinese 的糖醋里脊一道菜（392 张，88.5%），报告里缺「20 道菜整体对外多少」这一栏。补它只能自己收图；而收图真正的难点不是下载，是判断哪些图能算「外部」——拼贴、水印菜单、自己 test 里的同一张，混进一张，数字就是假的。
- **先补的漏洞**：results/tables/_fingerprint_cn241_21.json 原来只含 data/splits/cn241_21/{train,val} 的 21,031 张，**没有 test 的 3,858 张**。改了 results/_hash_cn241.py 的 split 循环为 ("train", "val", "test")，重跑得 **24,889 张**（2.8 MB，229 张/s）。用新指纹重跑 scripts/eval_external_cn.py，16chinese 仍是 398 候选 / md5 重 0 / 近似重 6 / 用 392 张、top-1 88.52%、accept 92.09%、accepted top-1 90.58%，结论不变——说明旧结果没被污染，但漏洞是真实的。
- **新工具 scripts/ingest_web.py**（三个子命令，共用参数放到 argparse parent parser，否则 --inbox 等要写在子命令后面才能被识别）：
  - \`scan\`：每图测 md5、64 位 dHash（与 results/_hash_cn241.py 同一配方）、拉普拉斯方差（_gray 到 320 宽）、collage_cues（窄幅近均匀带 _flat_runs + 贯穿全图强边）、frame_frac（外圈 4 条边里纯白/纯黑且低方差的比例）。直接判死：dup_cn241 / dup_batch / near_dup_batch / near_dup_cn241(h≤4) / small(<400) / aspect(>2.6 或 <0.38) / animated / unreadable / unknown_class / no_class。只标记：collage / seam / frame(≥0.75) / blurry(<40) / tiny_file(<15 KB)。输出 review.csv（utf-8-sig，Excel 直接开）+ review/sheets/<slug>_NN.png（每 96 张一页，8 列，编号与 idx 对应，红框=判死、黄框=有 flag）。
  - \`apply\`：只认 verdict 以 k 开头的行；重编码 JPEG（长边 ≤1600、optimize、progressive）并剥 EXIF（RGBA/P 先贴白底）；写 accepted/<slug>/，被拒的 shutil.move 到 rejected/<slug>/（不删，留着看当初为什么扔）；写 manifest.csv（file/label/w/h/kb/md5/verdict/url/note）。inbox/<slug>/sources.csv（file,url）里的 URL 自动进 manifest。
  - \`status\`：按 load_dishes() 的 20 道菜对 --target 打进度条。
- **修掉的三个真 bug**（都是自测抓出来的）：① 参数定义在顶层 parser 上，子命令后面传 --inbox 报 unrecognized arguments；② Path.relative_to(ROOT) 在相对路径入参时抛 ValueError（改为先 .resolve()，并加 _rel 兜底）；③ apply 的 load_dishes 改名后漏改一处，short 列表 NameError。
- **一处语义修正**：类名写错/缺类名原来只是 flags（会被 apply 当成 _unlabeled 收进去），改成 reject:unknown_class / reject:no_class。同时区分 load_dishes()（20 道计分菜）与 load_labels()（含 other_cn，困难负样本要收）。
- **测试 tests/test_ingest_web.py 8 个**：dHash 在半尺寸重压下 ≤4 位差异（用高斯模糊的合成图，比真照片更严苛）、拉普拉斯分得开清晰/模糊、2×2 网格触发 collage_cues 而单张不触发、白边卡片 frame_frac ≥0.75、nearest 的汉明距离与空指纹边界（返回 64）、scan 把重复/过小/极端长宽比/缺类名判成不同 reject 前缀、apply 输出无 EXIF 的 JPEG 且拒收项被移走而保留项原地不动、空目录返回 2。全套 **104 passed**。
- **自测脚本**：results/_web_selftest_build.py 造 9 张假图（正常、副本、半尺寸、2×2 拼贴、300×200、1600×400 全景、未知类、无类名、以及从 data/splits/cn241_21/test/baozi 直接拷的一张），results/_web_selftest_check.py 验输出。实测：借来的 test 图被判 reject:dup_cn241 并指出撞的是哪张，拼贴标 collage，全景 reject:aspect，副本 reject:dup_batch，缩图 reject:near_dup_batch(h=0)。
- **文档**：README §5.7.7（新增）、HANDOFF 待办 5 与复现命令、HISTORY 本节。

## 16. 第十三轮：20 道菜对外测试集（623 张，95.7%）（2026-11-21）

- **动机**：第十二轮只做了工具，没有数字；报告里最缺的一栏仍是「20 道菜整体对外多少」。这一轮把图收齐、逐张过目、跑出诚实数字。
- **收图 scripts/fetch_web.py**：Bing 图片搜索当索引。**关键坑**：普通 `/images/search` 只回首批 34 格，`first=36/71/106` 仍是同一页 → 改打 `cn.bing.com/images/async`（参数 q/first/count=35/mkt=zh-CN/qft=+filterui:imagesize-large，Referer cn.bing.com/images/search），first=35 才拿到新的一页；`search_many` 按 1+page*35 翻页、页间 sleep 0.4。**第二个坑**：查询模板一度写成 `["{zh}", "{zh} 食堂 快餐"]`，后者让 Bing 返回握手照、商务会议、地球插画（hot_sour_potato 联系表 133–150 号全是谈判照片）→ **查询只能用菜名本身**，删掉变体后清空重抓。下载改 ThreadPoolExecutor(max_workers=8)，`_grab` 并行取字节后按提交顺序回放以保持编号确定。实测 20 菜 817 张 **370 s**（旧串行版本同量级要 20+ 分钟）。
- **scan**：817 张 → 730 keep / 87 判死（small 54、near_dup_cn241 3+1、dup_batch 2、near_dup_batch 27），51 张带 flag（collage 26、seam 12、frame 2）。来源域名统计（results/_host_stats.py）：pic.nximg.cn 336、n.sinaimg.cn 160、img95.699pic.com 130、materials.cdn.bcebos.com 35…大量来自图库/资讯站，摆拍与错标风险高。
- **人工清洗（这一轮的主要工作量）**：先出 20 张总联系表看污染，再出 38 张逐类联系表 `review/sheets/_cls_<slug>_<page>.png`（results/_web20_cls_sheet.py，6 列×4 行、tile 250、每格标文件名与模型 top，top==slug 用暖黄、错标用红并加 `X <top>`），把 72 张错例另拼 4 张大图（results/_web20_wrong_big.py → _aud2_1..4.png）逐张核对。
  - **判据**：① 模型判成别的菜且目视确实是别的菜（我自己标错）→ 删；② 非成品菜照片（九宫格拼贴、大字水印/步骤图、卡通线稿、白底产品图、生食材）→ 删；③ **模型判错但图上确实是该类 → 留**，这些是模型真错，必须计入诚实数字。
  - 具体错标（举例）：sweet_sour_ribs 那批 19 张是无骨里脊/咕咾肉；baozi 18 张是烧麦/小笼/素材站棚拍/卡通；boiled_pork 10 张是蒜泥白肉、夫妻肺片、毛血旺、水煮牛肉；braised_pork 4 张是生五花肉/回锅肉；mu_xi_pork 3 张是青椒炒肉/韭黄肉丝；pepper_pork 5 张是农家小炒肉/生肉丝；di_san_xian 4 张是小炒肉/干煸豆角/大字水印；dry_fried_beans 6 张是扁豆/焯水过程/生豆角；farmhouse_pork 5 张是豆角炒肉/葱爆肉。
  - 判定存 `results/_web20_decisions.json`（提交时复制为 results/tables/web20_review.json），由 results/_web20_apply_manual.py + _web20_apply_manual2.py 把 107 张 **移动**到 `data/external/web20/rejected_manual/<slug>/`（不删）。
- **第一版数字（730 张）**：top-1 90.14% / 接受率 80.68% / 被接受 93.21%。清洗后两轮（730 → 630 → **623**）：**top-1 95.67%（596/623）、接受率 84.43%、被接受 96.77%**（results/tables/cn_web20.json）。第二轮又删 7 张：baozi 白底剖面产品图/花卷/卡通线稿、braised_chicken 菠萝咕咾鸡/蒸整鸡、tomato_egg 只有番茄块没有蛋。
- **逐类**：最弱 braised_chicken 75.0%（n=32）、braised_pork 84.6%、mu_xi_pork 89.5%、sweet_sour_pork 92.1%，其余 16 类 94.7–100%。接受率最差 baozi 31.6%（19 张只放 6 张）、boiled_chicken 61.5%、fried_noodles 72.1%、cola_wings 76.2%。
- **误拒分解（results/_web20_reasons.py）**：537 accept / 47 domain / 25 other / 14 weak。域头仍是最大误拒源，集中在 baozi（19 张里 9 张）、boiled_chicken 11、cola_wings 9、fried_noodles 7；这四类 p_domain 均值 0.44/0.65/0.69/0.71，其余 16 类 ≥0.85。反事实（_web20_counterfactual.py）：去掉域头接受率 84.4→90.2%、top-1 不变；去掉 other 头 87.8%；去掉弱门 87.5%。→ **域头在内部五集净赚（§5.7.3），在网图上净亏**，因为网图是浅景深棚拍特写，域头学到的是「食堂托盘/深色桌布」场景而非菜本身（results/_web20_vs_test.py：web20 median_blur 802 vs 内部 test 505，plain_frame 0.003 vs 0.005，mean_frame 0.027 vs 0.32）。
- **27 张错例**：braised_pork→sweet_sour_ribs 6、braised_chicken→sweet_sour_ribs 4（重糖色小块肉）、braised_chicken→farmhouse_pork 3、mu_xi_pork→farmhouse_pork/fried_noodles 4、sweet_sour_pork→cola_wings 2。
- **和内部 test 的关系**：内部 test 79.83% 含 1,396 张 other_cn（36%），只算 20 道菜是 87.41%；外部 95.67% 更高，是因为网图全是单菜特写、主体占满、光线干净——这个差距正好量化「摆拍 vs 托盘」有多难（对应 §5.7.5 托盘 F1 44.0%）。
- **冻结**：图片不进 git（.gitignore 的 data/*），入库 results/tables/web20_manifest.csv（623 行：file/label/top/accept/p_other/p_domain）与 results/tables/web20_review.json（每张被删的理由）。此后不再增删——要扩就新开 data/external/web20_v2，两套都报。
- **测试**：tests/test_fetch_web.py 的 test_query_templates_cover_every_dish 还在引用已删除的 QUERY_TEMPLATES 列表（重命名成单数后没改），修为 QUERY_TEMPLATE 并加注释说明为什么不加语境词。全套 **114 passed**。
- **文档**：README §5.7.8（新增）、HANDOFF（标题/§1 外部集行/§3 待办 5/§5 复现命令/§7 地图）、HISTORY 本节。

## 17. 第十四轮：论文按食堂主线重写（2026-11-21）

- **动机**：课程要求英文 IEEE 论文 6–9 页、正文五节、定量结果必须真实运行。旧 paper/main.tex 全文 **0 行**写食堂线（CNFOOD / 21-way / domain probe / 623 张网图全部 0 命中），只讲 20 类 Food-101 + 1000 张合成代理域，最后构建停在 2026-11-15；10 页也超出 6–9 页建议。六天实验全没进论文。
- **结构改造**：把 paper 拆成 paper/sections/ 十个节文件（00_preamble / 01_abstract / 02_intro / 03_related / 04_dataset / 05_method / 06_experiments / 06_baseline / 07_discussion / 08_conclusion），新增 paper/_assemble.py 按序拼成 main.tex。**paper/_build_tex.py 已删除**（旧的 @→反斜杠真源，全文见 git 历史），改节文件后重拼，别手改 main.tex。
- **主线替换**：标题改为「Chinese Canteen Dish Recognition with Calorie-Range Estimation: Pre-Training Scale, Open-Set Gating and Cross-Domain Evaluation」；摘要/引言/相关工作/数据/方法/实验/局限/结论全部以 21 路食堂头为主线，西餐 20 类降级为第 VI 节基线（压缩后保留 E1–E8 主表与复杂度表）。
- **砍掉的内容**：原 §Distillation 整节（含 tab:distill）、§Qualitative Analysis 整节、Grad-CAM 图、calibration 图、TTA 段，共约 3 页；页数从 10 压到 **9**（达标）。
- **新增图**：results/figures/cn21_confusion.png（21 路行归一化混淆矩阵，红框标 other_cn 行）、results/figures/cn_gate.png（六集接受率双柱，域头开/关）。两张都由 scripts/make_cn_figures.py 代码生成，与 §V-C/§V-D 的数字同源。
- **新增数字宏**：scripts/make_paper_numbers.py 追加 cn*/gate*/web*/ext*/abl*/route* 约 70 个宏，全部从 results/tables/*.json 读，不手写。其中 cnDishAcc / cnOtherRecall / cnMacroFone 由 21×21 混淆矩阵复算（不是读 per_class 均值）。
- **三个编译坑**：① **TeX 控制词不能含数字**——\cn21Test 会被解析成 \cn + 21 + Test，报 Undefined control sequence，全部改名 \cnNoPreTest / \cnNoPreVal；② 表格行尾被写成三个反斜杠报 Misplaced \noalign，用正则收成两个；③ numbers.tex 里的千分位曾写成 18@{,}817（那是已废弃的 _build_tex.py 的转义约定），改为 {,}。
- **数字一致性**：正文里写死的 97.5 / 5.4 / 96.4 / 5.9 / 97.2 / 5.0 / 5.6 全部换成宏；接受率那句「84.4% against 84.4%」是笔误（应为 web 84.4 vs test 90.3），已改。
- **引用**：references.bib 新增 6 条——cnfood241（Mendeley DOI 10.17632/fspyss5zbb.1）、xiong2026cnfood（PLOS One 21(9):e0358248）、chen2017chinesefoodnet（arXiv:1705.02743）、scheirer2013openset、bendale2016openset、patzer16chinese；scheirer 的 @inproceedings 字段用 journal 会报 empty booktitle，改 @article。
- **构建命令**：python scripts/make_paper_numbers.py → python paper/_assemble.py → cd paper; pdflatex main && bibtex main && pdflatex main && pdflatex main。README §7 与 scripts/README_template.md 同步。

## 18. 第十五轮：演示视频分镜与分镜数字校验（2026-11-21）

- **动机**：课程要求 2–5 分钟演示，展示模型在**未参与训练的新样本**上的效果（results/_docx.txt:186）。论文已经 9 页定稿，剩下的交付项就是演示。但演示有个隐蔽风险：分镜里要念的具体数字（"90.4%"、"域头只有 23%"、"汉堡 + 薯条 + 牛排"）只对某一套权重成立，重训或重校准后静默失效，**录到一半才发现**。
- **录屏能力先探清楚**：本机无 ffmpeg；tools/ 只有 cloudflared.exe、ngrok.exe；venv 无 imageio / imageio_ffmpeg / moviepy / cv2 / mss / pyautogui / playwright / requests；pip install websockets 报 "ERROR: Could not find a version that satisfies the requirement websockets (from versions: none)"（无外网 PyPI）。Edge 157.0.4341.60 可 --headless=new --screenshot 截图但不能录屏。→ **结论：演示视频只能用户自己录**（Win+G 或手机拍），我们负责把分镜、素材、口播稿、校验做扎实。
- **11 张镜头**（data/external/demo_shots/，全部未参与训练）：01 酸辣土豆丝、02 红烧肉、03 地三鲜、04 包子、05 披萨、06 不是菜、07 鱼香肉丝（清单外）、08 麻婆豆腐（清单外）、09 北京烤鸭（清单外）、10 西式拼盘、11 食堂拼盘。来源混合：01/02/03/05 取自 623 张网图，06 取自 negatives，07 取自 cn241_21_ood，08 取自 16chinese，10/11 取自混合餐盘的 mix_02 / mix_13。
- **scripts/prepare_demo_upload.py**：把 11 张复制成中文文件名到 data/external/demo_upload/（01_酸辣土豆丝.jpg … 11_食堂拼盘.jpg）。理由很实际——网页上传后**不显示文件名**（src/foodcls/static/index.html:961-983 的 showPreview 只设 img.src），录屏时观众只能靠资源管理器里的文件名判断"我现在拖的是哪道菜"。
- **scripts/check_demo_shots.py**：把 11 张图 × 4 个标签（/api/cn/predict、/api/predict、/api/wide/predict、/api/mixed/predict）重放一遍，只比视频真正展示的字段（in_scope / threshold / domain / suggest / top / prob / plate_kcal），与 results/tables/demo_shots.json 对比；漂移 exit 1 并逐字段打印 a -> b，--update 覆盖基线；服务连不上 exit 2 并提示 scripts/start_demo.ps1。**踩坑**：初版在 main() 里写 global BASE_URL，但模块级 BASE_URL 已被用作 --url 的默认参数 → "SyntaxError: name 'BASE_URL' is used prior to global declaration"；改成把 url 当参数传给 snapshot() 后正常。
- **11 个镜头的实测数字**（results/tables/demo_shots.json）：酸辣土豆丝 cn 95.1% / 阈值 **0.36**（域 0.9992 ≥ 0.90 触发放宽）/ 150–210 kcal；红烧肉 99.3% / 390–520 kcal；地三鲜在单菜标签被拒（top 蛋炒饭 39.1%）且**给出"换到食堂菜"按钮**，换过去 98.1%；鱼香肉丝食堂拒识（其它中餐 80%）、116 类给 53.7%；不是菜那张 not_food=True 无候选；食堂拼盘 炒青菜 65.3 + 干煸豆角 65.1 + 辣子鸡 51.3 / 550–840 kcal；西式拼盘 汉堡 100% + **华夫饼 87.9%（应为薯条）** + 牛排 56.2%（误检）/ 1100–1500 kcal。
- **两个刻意的"不美化"**：① 混合餐盘那一段保留失败案例（薯条被判成华夫饼、多检出一块牛排），因为 plate-F1 只有 54.5，讲"很准"会被现场打脸；② 包子那张别当"阈值放宽"的例子——它的域概率只有 0.857 < 0.90，阈值仍是 0.4088，正好可以讲"域头不确定时保守"。
- **实测延迟**（results/_demo_latency.py，整条 HTTP 往返含上传）：cn 89–138 ms、single 29–76 ms、mixed 37–88 ms。payload 里**没有 elapsed_ms**，网页上那个 1.25 s 是端到端含上传的，随机器变化 → 视频里只说"单张百毫秒级"。
- **产出**：docs/演示视频分镜.md（分镜表 11 镜 + 逐镜口播稿 + 每镜头确切数字表 + 录制前检查 + 现场演示备选）、README §6.3、HANDOFF 第十五轮与待办 8、本节。

## 19. 第十六轮：A/B 改进落地——集成上线、米饭拆第 22 类、域头重拟合（2026-11-26）

- **动机**：第十六轮开头盘了一遍「除食堂实拍数据外还能改什么」（A 类零新数据、B 类现有数据再挖）。用户挑明「先把 A、B 类做完」，于是按 A1–A6 / B1–B3 九项逐条落地。**没有一项依赖新采数据**。
- **A2 先修一个静默 bug**：scripts/eval_mixed_plate.py 的逐类阈值原来把 40 类矩阵配上后 20 个类名（cuts 与类别错位），逐类阈值后的 plate-F1 一直偏低 0.17–0.37；改成两段切片后 **wF1 53.97→54.14、cF1 56.07→56.44**。
- **A1 五模型集成上线**（README §5.7.9 ①）：成员 aug / f101n / f101n_nodedup / f101n_e24 / seed7，全部 resnet18 + 20 类。先补齐五个 run 的 val 集成缓存（results/_ens_collect.py 的 SPLITS 加 val），再用 scripts/fit_ensemble_temperature.py 在 2,000 张 val 上最小化 NLL 拟合**统一温度 0.63**。test 94.40% / ECE **1.52%**（单模型 93.40 / 2.75）；代理域 76.10 / 2.63；重抽种子 73.50 / 4.35。**门控不动**：阈值仍 0.32，且只读 0 号成员（f101n）的池化特征，因为 foodgate.json / packaging.json 是在它上面拟合的。app.py：`_view_probs` 接受模型列表（先平均 logits 再除温度）、新增 `_narrow_models()`、`analyse_wide` 的 narrow 分支改走它、health 加 ensemble 块。`scripts/start_demo.ps1 -NoEnsemble` 与 `FOODCLS_ENSEMBLE=0` 可退回单模型。延迟 4.5 ms → 18.7 ms（六视图）。
- **A5 米饭拆成第 22 类**（README §5.7.9 ②）：米饭 = CNFOOD-241 第 172 类，cn241_all 里 train 811 / val 90 / test 66，原来并进 other_cn 桶。新脚本 scripts/prepare_cn241_rice.py 从 cn241_21 硬链接 20 道菜、从 cn241_all 硬链接 rice、按同一 pool/heldout/CAP 重导桶（只跳过 172）→ **data/splits/cn241_22**（桶 2,088/348/1,388，比 21 路各少 12/2/8，正好是米饭；other_pool 175→174）。**关键约束**：rice 刻意**不进** classes_cn.py 的 CN_CLASS_NAMES——plate_classes.py 用它派生 40 类餐盘表，加进去会变 41 类、废掉 plate40 权重；改为派生 CN_MENU_* 供 22 类头使用。app.py 把「菜数」动态化：_state 里的 cn_names / cn_zh / cn_kcal / cn_portion / cn_dish_count / cn_other_index，scope_of / payload / _tab_scope / /api/cn/classes / health 全部读 _state（回落 20 类常量），桶位置一律取最后一维。
- **22 类头的成绩**：8 epoch，best epoch 7 val 87.53、T=0.774；**test top-1 80.54 / top-5 98.06 / ECE 5.44（n=3,916）**，对照 21 类 79.83 / 97.64 / 5.11（n=3,858）。**米饭类 87.88%**、桶 68.30%（21 类 66.48%）。20 道菜宏平均 87.28→**86.97**（−0.31）：涨的是糖醋里脊 +4.6、青椒肉丝 +4.6、手撕包菜 +3.1、黄焖鸡 +3.1、红烧肉 +3.1；跌的是辣子鸡 −4.6、鸡蛋羹 −3.8、炒面 −3.1、包子 −3.1。
- **22 类的五集决策链**（results/tables/cn_other_22.json / domain_gate_22.json）：清单内 **90.43%** / 清单外中餐 20.56% / 没见过的中餐 25.00% / 其它中餐桶 6.81% / 真实西餐照 10.00%，对照 21 类的 90.33 / 16.11 / 23.71 / 5.20 / 13.00——**每一集都更好**。门控阈值沿用 **0.4088**：22 类 val 5% 分位是 0.4064，几乎相同。
- **域头必须跟着换**（README §5.7.9 ④）：域判别头在主干池化特征上拟合，旧 21 类头套到 22 类骨干上会漂移——实测 AUC 0.9779→**0.9513**，西餐域概率均值 0.100→0.251。用 22 类骨干重抽 37,696 张特征（extract_domain_features.py 新增 --data-root，并修了 cn_ood 路径被前缀重写误伤的 bug）后重拟合：**C=0.03、阈值 0.2868、val AUC 0.9831**（旧 0.9737），保留 95.0% 中餐的同时拒掉 90.25% 西餐（旧 85.1%），f101_te 接受率 14.4%→9.7%。
- **A6 服务侧与文档**：① 装 pillow-heif 1.9.0 并加 _register_heif()，iPhone 的 HEIC 照片能直接上传（health 的 heif 字段可验），五处 400 文案统一成 UNREADABLE_IMAGE；② CORS 中间件（FOODCLS_ORIGINS，默认 *——demo 无 cookie，token 走 query/header）；③ /api/* 请求计数中间件 + health 的 requests 块（n / errors / ms_avg / ms_max / last_status），5xx 或 >3 s 打 WARNING；④ 论文 06_baseline.tex:181 的 20 independent sigmoids 改为 **40**（餐盘头一直是 40 类）；⑤ docs/HISTORY.md 章节号 12/13/14 与 8–11 轮重复，已重排为 11–18。
- **A3 搭配先验：实现了、评测了，不上线**（README §5.3 末尾）：新模块 src/foodcls/plate_prior.py 给 40 类标角色（主食 / 主菜 / 配菜 / 甜点），配对称权重（主食-主菜 1.00、主菜-配菜 0.90、主食-配菜 0.75、主菜-主菜 0.55、配菜-配菜 0.50、主食-主食 0.35、甜点-甜点 0.70、中西混搭 0.25、兜底 0.02），train_mixed.py --pairing-prior 时替换 pair_indices / MixedPlateDataset 的均匀抽样，并新增 scripts/eval_pairing_prior.py 做「同一套 prior=False 验证盘 + 同一阈值」的交叉评测。结果：西餐 0.35 53.17→**54.04**、食堂 0.35 55.89→**56.83**、真实照盘 0.30 44.38→**46.87**；但逐类阈值不稳（炒青菜被校到 0.68），演示托盘 11 号从 3 样掉到 2 样，净收益不到 1 pt。**默认关闭**，这是本轮唯一没上线的一项。
- **A4 反馈回流**：新增 scripts/build_feedback_split.py，把 data/splits/feedback/labels.csv 按 mode 分到四个标签空间（single / cn / wide / mixed），物化成 data/splits/feedback_built/ 并写 results/tables/feedback_split.json；单菜模式要求 corrected 恰好一个、mixed 行支持划掉（纯划掉时回落到 predicted 并计入 weak_positive）。配套 tests/test_feedback_split.py 11 个用例。**但 CSV 里只有 2 条自测样本，还没有数据可训**——管线通了，等真机纠正。
- **B1 canteen_real 逐类拆解**（scripts/eval_wide_real_detail.py → results/tables/wide_real_detail.json）：100 张真实照的 16 个文件夹**全是西餐类名**。宽头全开 116 类 top-1 **71.0%**，限制在 20 个西餐标签内 **89.0%**；29 张全开错、其中 25 张的 top-1 落在 20 类之外。**restricted 口径的 11 张错里 5 张是披萨**（披萨类内 acc 只有 0.545，常被判成 lasagna / hot_dog / pancakes）；答对平均置信度 0.777、答错 0.430。
- **B2 食堂头退化曲线**（data.py 的 degrade_canteen_image 加 strength 参数，scripts/eval_cn_degrade.py）：6 档强度、每类 20 张共 440 张。**top-1 从 0.850 掉到 0.746（−10.4 pt），门控通过率从 0.920 掉到 0.834（−8.6 pt）**；0→0.6 段掉 7.3 pt，0.6→1.0 再掉 3.1 pt，是缓坡不是悬崖。随机数抽取顺序与 strength 无关，同一 seed 只改伤害量，默认 1.0 与旧行为一致。
- **B3 8 张真实混合托盘**（scripts/eval_mixed_real.py → results/tables/mixed_real.json）：5 张有标签的托盘 **P 0.600 / R 0.300 / F1 0.400**；3 张无菜托盘里 2 张误检。三个病灶：① pancakes 从没被单独检出过（4 张煎饼盘全被 waffles 吃掉）；② 中式类会吸走西式托盘（004→fried_noodles、006→cola_wings、008→farmhouse_pork）；③ 空托盘误检（007→donuts 0.94）。
- **测试**：本轮新增 tests/test_feedback_split.py（11 例），全量 **125 passed**。

## 20. 第十七轮：文档收尾、重新打包与提交（2026-11-26）

- **演示分镜按新基线重算**：22 类头 + 新域头改变了 cn 分支的每一个概率，scripts/check_demo_shots.py 首跑 18 处 DRIFT（全是 single / wide / cn，mixed 分支不动——餐盘头没换），已 --update 覆盖 results/tables/demo_shots.json（旧基线备份 results/_demo_shots_before_ens.json 与 _demo_shots_before_cn22.json）。docs/演示视频分镜.md 同步：镜头 3 **95.1%→97.2%**、镜头 4 **99.3%→99.5%**、镜头 5 换台后 **98.1%→97.9%**，域概率 0.9992→0.9981 / 0.9997→0.9992 / 0.9999→0.9998；口播「食堂菜管 21 路」改为 **22 路（20 道菜 + 米饭 + 其它中餐）**。
- **一条注意事项整个作废**：原文说「包子那张域概率只有 0.857 < 0.90，阈值仍是 0.4088，正好讲域头不确定时保守」——22 类域头在包子上给 **0.9334 ≥ 0.90**，阈值自动放宽到 0.36、包子 93.2% 被接受，这条已经反过来。改写为「包子这张现在会放宽阈值」，并把讲保守的例子换成 **08 麻婆豆腐（域 0.8499 < 0.90，阈值仍 0.4088）**。
- **README**：§5.3 末尾新增「搭配先验 A/B（已实现、已评测，未上线）」；§5.7.3 标题标注「21 类，已被 5.7.9 取代」；**新增 §5.7.9「部署侧收尾」**（11 个小节：集成 / 米饭 22 类 / 五集表 / 域头重拟合 / 逐类阈值修复 / 退化曲线 / 真实照逐类 / 8 张 mixed_real / 反馈回流 / 服务侧三件 / 文档订正）；§6 食堂模式整条与打包 bullet 重写；§5.7 / §5.7.2 / §5.7.6 的交叉引用一并指到 5.7.9。
- **HANDOFF 全篇刷新**：标题行改第十七轮；四模式表第①行改成五模型集成（94.40 / ECE 1.52 / 18.7 ms）、第④行改成 22 路（80.54 / 98.06 / 5.44 / 米饭 87.88）；五集数字改 90.43 / 20.56 / 25.00 / 6.81 / 10.00；服务 job 改 **pwsh-5baf0a9a8c9549fa**、health 预期值改 cn_classes 21 / domain 0.2868 / cn_temperature 0.7745 / ensemble 5 / heif true；常量表、env 列表、复现命令全部同步；测试数 114→**125**。
- **重新打包**：scripts/package_demo.ps1 已含四个集成成员与 cn241_22_pre。实跑输出 **327.6 MB / 286 项**（解包约 369.9 MB；最终版已含本轮两节 HISTORY），8 份 best.pt（集成五份 + plate40 + cn116 + cn241_22_pre）+ ensemble_calibration.json + 22 类版 domain_head.json。
- **回归**：pytest → **125 passed, 1 warning in 7.65 s**；scripts/check_demo_shots.py → **all 11 shots match**；/api/health 实测 cn_classes 21 / ensemble 5 (T=0.63) / domain 0.2868 / cn_temperature 0.7745 / heif true。
- **产出**：README §5.3 / §5.7.3 / §5.7.9 / §6、HANDOFF 全篇、docs/演示视频分镜.md、本节。提交 **d07c491**（43 个文件：源码、脚本、结果表、文档、论文 40 sigmoids 订正）+ **a3bb31f**（重打包后的 domain_head.json、mixed_plate 表、paper/main.tex）；dist/FoodDemo.zip 327.6 MB 不入库（.gitignore）。

## 21. 第十八轮：论文补训练曲线、门控图按印刷宽度重画、引用整改（2026-12-01）

- **动机**：正文写「预训练让食堂头 +4.4 pt」却只有一张表，读者看不到这条增益是怎么来的；同时上一轮的引用体检发现两处硬伤——references.bib 里的 tan2019efficientnet 对应**不是我们跑过的任何一个 run**（引用它就是虚假引用），而 THOP 算的 MACs 在正文与表 VI caption 里出现了两次却一次都没引。
- **新增 Figure 1（训练曲线）**：新脚本 scripts/make_cn_training_figure.py 从 results/tables/<tag>.json 的 history 键读 epoch / val_acc / best_epoch（食堂 run 没有 history.csv，数字都在 tracked 的 run table 里），画 2×1 panel。(a) cn241_21 与 cn241_21_pre 的 8 个 epoch：71.8 起步对 81.7，**每一轮都在前面**，差值 9.89 → 5.24（论文写「narrowing from 9.9 to 5.2 points but never closing」）。(b) 三项负结果（strong / bal / focal）与部署版对照：epoch 4 之后全部落进 0.5 pt 的种子噪声里，这正是它们被判为负的原因。图注写「read from the recorded run tables」，因为没有一个点是手填的。
- **顺手删掉一句错话**：旧稿说预训练「one epoch 后领先 3.5 points」，实测是 9.89，已整句替换。
- **门控图重画**（解决印出来字太小）：scripts/make_cn_figures.py 的 fig_gate() 把 figsize 从 (6.4, 2.6) 改成 **(3.5, 1.95)**——按 IEEE 单栏实际印刷宽度作图，此后脚本里写的字号就是读者看到的字号，不再靠缩小系数猜。x 标签全部改短（canteen val / test (20 dishes) / unseen (15 dishes) / non-Ch. food / non-food / real (16)），柱上数字 4.6 pt、图例 5.2 pt 两列置顶、y 上限 122 给图例让位。**坑**：`ax.set_yticks(ax.get_yticks(), fontsize=5.2)` 会抛 `ValueError: Incorrect use of keyword argument 'fontsize'`（只有同时给 labels 才能用），必须改 `ax.tick_params(axis="y", labelsize=5.2)`。
- **引用整改**（results/_chk_cite.py 实测 cited 21 / bib 21 / UNCITED [] / MISSING []）：① 03_related.tex 把「ImageNet 预训练 + 微调」的出处补成 zhou2016food 首次提出、liu2016deepfood 证明它也胜过手工管线；② 06_baseline.tex 的 ResNet-18 / MobileNetV3-Small 加 he2016resnet / howard2019mobilenetv3；③ references.bib **删除 tan2019efficientnet 整条**；④ 新增 thop 条目（Zhu, Ligeng，2018），在 05_method.tex:92 与表 VI 的 caption 各引一次，排版后是参考文献 [19]。
- **9 页约束又打了一轮**：加完图变 10 页，试过跨双栏 figure*（页 5/6/7 出现大片空洞、仍是 10 页）和只挪图位置（无效）。真正有效的是把已有图缩小：confusion 两张 subfigure 0.44→**0.34\textwidth**、demo_cn.png 0.95→**0.74\columnwidth**、cn_gate 反而放到 `\columnwidth`（图本身变矮）。**关键实验**：cn_training_curves 的宽度 1.0 与 0.96 都是 10 页，**0.92 才是 9 页**——这条约束写进了 HANDOFF，下次别再从 1.0 试起。
- **数字零漂移**：scripts/make_paper_numbers.py 重跑后 paper/numbers.tex **逐字节未变**，说明这一轮只动了呈现，没有动任何成绩。
- **回归**：pytest → **125 passed, 1 warning in 11.42s**；paper/main.pdf **9 页 / 2,507,594 B**，各页底部 slack 均 > 24 pt，main.log 无 Undefined reference、无 ≥20 pt 的 Overfull hbox。
- **提交 22e081c**（11 个文件，+196/−44）：sections 四个、references.bib、main.tex（拼装产物）、两张图与两个画图脚本、docs/复现路径.md 的 `# 34 passed` → `# 125 passed`。

## 22. 第十九轮：4 分钟汇报 PPT 三件套（2026-12-09）

- **动机**：课程最终汇报需要 4 分钟 PPT，要求包含实验原理与实验结果；至此项目交付物补齐最后一块（论文、演示视频分镜、代码、数据管线之后）。
- **产出三件**：docs/4分钟汇报PPT.pptx（10 页 16:9，微软雅黑中文字体，深蓝主色 + 橙强调）、docs/4分钟汇报PPT.pdf（COM 导出 578,533 B）、docs/4分钟汇报口播稿.md（逐页时间预算 12/25/25/30/25/25/30/25/25/18 s，总 4:00）。
- **构建脚本入库**：scripts/make_report_ppt.py（从 results/_build_ppt.py 加 docstring 落库）。所有数字读 tracked 资产：paper/numbers.tex 宏 + results/figures/*.png；零手填数字。
- **10 页结构**：S1 封面四统计卡（79.8→81.5% / +4.4pt / 95.7% / 5 组门控）→ S2 任务与三挑战 → S3 数据四层表（CNFOOD-241 153,746 张预训练 / 21 类 18,817 张 / 623 网图 / 392 名菜）→ S4 原理一：两阶段受控训练 + 部署三组件（六视图 / 温度校准 / 五模型集成）→ S5 原理二：门控四信号 + 热量区间公式 → S6 结果一：Food-101 西方基线（66.0 vs 91.8）→ S7 结果二：食堂主线 75.4→79.8 + 负结果（strong 79.9 / bal 77.7 / focal 79.8）→ S8 结果三：门控六评测集（代价 1.2pt 买 −31%/−66%/−28% 域外接受率）→ S9 结果四：外部集 + 部署（95.7% / 88.5% / F1 54.5 / 68 ms / 328 MB）→ S10 总结 + 局限。
- **口播稿初版太长的教训**：v1 备注 2,071 字 ≈ 7 分钟，远超 4 分钟预算；重写为 943 音节 ≈ 3:47（按 250 字/分），留呼吸与翻页余量。教训：每页时间预算先定、再按预算写字数（预算秒数 × 4.2 字/秒），否则必然超时。
- **验证链**：① 字体宽度自检 results/_check_ppt.py（PIL msyh.ttc 真实字宽折行估高）→ issues 0；② PowerPoint COM 导出 10 张 PNG + PDF；③ 像素检验 results/_px_check.py（bbox / 顶带色 / 页脚 / 右缘橙条）→ 10 页全过。当前模型无图像输入，靠脚本化像素检验代替目视。
- **环境坑（本轮新发现）**：read 工具在路径含反斜杠+中文时会把它吃成转义（路径拼错）——用正斜杠 E:/项目作业/... 代替。office_render / read_image 在 glm-5.3 下报 does not declare image input；PowerPoint COM 可用而 LibreOffice 不可用。

## 23. 第二十轮：按参考答辩 PPT 改进汇报 PPT（2026-12-10)

- **动机**：用户给了一份别人的答辩 PPT（C:\Users\13561\Downloads\校园食堂菜品识别与热量估算答辩.pptx，山东大学同学），要求「根据这个 PPT 改进我的 PPT，但不要太相似」。参考 PPT 是 DINOv2 冻结骨干 + 180 类 + Grounding DINO + Nutrition5k 的技术路线，与我们的 ResNet-18 两阶段 + 门控拒识完全不同，因此**只借呈现手法，不碰任何内容与数字**，天然避免雷同。
- **三项改进**：① 每页 PPT 备注首行加「讲述用时 N 秒」（12/25/25/30/25/25/30/25/25/18 = 240 s，口播稿重提后预算不变）；② 多数页底部加细字来源脚注（split_counts.json / cn241_21*.json / domain_gate_pre.json / cn_web20.json / cn_external.json / tab_route.json / make_paper_numbers.py）；③ S7 负结果从一句话改成 4 行对照表（更强增广 79.9 / 类平衡 77.7 / focal 79.8 对照 79.8，附 ±0.5 pt 噪声说明）；另外封面加「汇报人：＿＿（提交前请填写）」占位。
- **验证**：布局自检 results/_check_ppt.py 从 1 处溢出修到 issues 0（S7 两行结语框 0.34→0.44 in、表行 0.34→0.32 in）；PowerPoint COM 重导 10 张 PNG + PDF（598,678 B）；像素检验 results/_px_check.py 10 页全过；人工目视 S1/S3/S5/S7 渲染，脚注与表格位置正确、无遮挡。
- **口径不变**：10 页、4 分钟节奏、943 音节口播稿、全部数字来自 tracked 资产；PDF 从 578,533 → 598,678 B。

## 24. 第二十一轮：汇报 PPT 精简到 8 页，保留技术术语（2026-12-10）

- **动机与纠正**：用户先要求「有的地方太专业，把页数缩减到 8 页」，实现时误把术语改成口语；用户随后纠正「不用把术语改成更口语的说法，光压缩到 8 页就行」。最终从 10 页删去 Food-101 西方基线与完整数据划分两页，保留 815198f 的原技术术语。
- **8 页结构**：封面 / 要解决的问题 / 两阶段训练 / 拒答与热量 / 中文预训练效果 / 拒答代价 / 外部集与部署 / 总结。每页带来源脚注与讲述秒数（12/28/28/28/32/32/30/38 = 228 s）。
- **保留技术表述**：「两阶段受控训练」「域探针」「logits」「ECE」「focal loss」「类平衡」等原有术语与负结果对照表全部保留；仅调整页号、分母（/8）与备注时间编号。
- **验证**：脚本内置估算 issues 0；PowerPoint COM 导出 8 张 PNG（results/_ppt_render/）+ PDF（543,442 B）；8 页拼图人工目视无溢出；口播稿由 8 页技术备注重提（190 秒重排）。
- **环境坑**：项目 venv 无 python-pptx，构建改用内置 Python；旧 PDF 被 WPS 占用无法覆盖，先导出临时名再复制。
## 25. 第二十二轮：不用 PPT 的现场演示手册（2026-12-14）

- **动机**：用户课上不再用 PPT，改成拿网页现场演示，要一份完整步骤。已有 docs/演示视频分镜.md 是录屏分镜（11 镜、3 分 40 秒、含要删的两镜），不适合照着现场点。
- **新增 docs/现场演示步骤.md（174 行）**：§0 一句话流程（8 次拖拽）、§1 课前准备（起服务 + 三条自检 + 桌面摆好 + 手机访问）、§2 现场 3 分钟 8 个动作表 + 逐句口播、§3 数字卡、§4 六个可能被问的问题、§5 翻车预案、§6 三条铁律、§7 打勾清单。
- **8 个动作**（标签 + 文件 + 屏幕数字，全部 2026-12-14 在活服务上复测）：01 酸辣土豆丝 97.2%/150-210 → 02 红烧肉 99.5%/390-520 → 03 地三鲜走单菜拒识（蛋炒饭 35.5%）点换台按钮回食堂 97.9% → 06 不是菜 not_food（冰淇淋 93.2% 标仅供参考）→ 05 披萨走食堂拒识（域 3.2%）换单菜 99.4% → 08 麻婆豆腐拒识（域 85% 低于 90%，阈值没放宽）→ 11 食堂拼盘 550-840 kcal → 10 西式拼盘 1100-1500（保留误检）。
- **按真实 UI 校正的坑**：① 页面默认停在单菜识别（index.html:301），不点标签就答错模型，所以每步都写点哪个标签；② 标签文字由 health 的 cn_classes 覆盖成食堂家常菜 21 道（index.html:1097），静态 HTML 里的 20 道只是初值；③ 换台按钮文案来自服务端 suggest.tab，是换到食堂菜（_SCOPE_SPECS 里 tab 为食堂菜，app.py:805），与标签栏的食堂家常菜 21 道不同字；④ 06 不是菜在单菜模式不是不给候选，top3 仍有冰淇淋 93.2%，只是标仅供参考（index.html:565），口播必须讲这句；⑤ 08 的换台按钮别点：suggest_tab() 只保证目标标签门控愿接，不保证答对，点过去单菜答披萨 91.5%（app.py:1044-1070）。
- **命令可跑性**：本机 PowerShell 里写相对路径 .venv 的 python 会报无法加载模块 .venv，文档里统一改成用调用运算符加绝对路径（E 盘项目作业下的 .venv）；健康端点是 /api/health（/health 是 404）；。
- **门控代价口径改正**：原稿写用 1.2 pt 换 31%，与 README §5.7.3 不符；改成清单内 94.4 到 89.6（两版 4.8 pt，域头这版 1.7 pt），非中餐误接受 20.4 到 9.7、真实西餐照 21 到 13%。
- **docs/演示视频分镜.md 同步**：§0 录制前检查的 curl / python 命令改可跑形式（/api/health、绝对 venv 路径）；§5 如果现场演示（不录屏）改成指向新手册，并把 dist/FoodDemo.zip 解压后双击 启动网页演示.cmd 这条错说法（zip 里没有 .exe/.cmd）改成先装 Python 加 pip install，真正兜底是服务已跑加截图加数字卡。
- **验证**：scripts/check_demo_shots.py 对活服务 → all 11 shots match（exit 0）；curl /api/health 200、/health 404；prepare_demo_upload.py 重拷 11 张中文名；数字卡里的 97.2/99.5/35.5/97.9/93.2/99.4/53.7/63.3/87.9/65.3 全部能在 demo_shots.json 找到。
- **提交**：252ed91 Add a hands-on demo runbook for presenting without slides（docs/现场演示步骤.md 新增 + 演示视频分镜.md 改写，2 文件 +183/-7），已 push。
## 26. 第二十三轮：真实四格托盘的「分格托盘」标签（2026-12-14）

- **动机**：用户拿一张真实四格白塑料托盘照（左上白米饭+黑芝麻 / 右上番茄虾仁 / 左下番茄炒蛋+肉末 / 右下干煸豆角，蓝针织布背景 + 木筷垫 + 鸡蛋 + 柠檬水 + 圣女果）说「混合餐盘功能不太行」——旧 /api/mixed/predict 对这张图只报出一样（tomato_egg 0.79），因为它是整图 40 类多标签 sigmoid，没有区域切分。
- **诊断（未改代码前的四轮取证）**：几何能校正（min-area-rect + 透视投到 480×316，托盘摆正）；但塑料肋与白米饭在 RGB/HSV 上同色（rice S 0.037–0.099 vs 肋 S 0.03–0.09），四种分割（颜色掩码 / 纹理 s5 / 投影剖面 / hull 补洞）都不稳；多视图 max 池化会把 40 类头刷出 13 个假阳性；滑窗 150 tiles 也只有米饭一个干净命中，且 1.5 s/图 CPU 不可接受。结论：不要追「自动找格」，改成 2×2 硬切。
- **选型实测**：50 张合成 2×2 托盘 / 200 格（results/_tray_eval2.py）——整图输入「四样里命中任意一样」只有 72%；逐格 center 变换（Resize 256 + CenterCrop 224）+ 每格内缩 pad 0.04 = 200/200 top-1 100%（pad 0.02 是 99.5%，pad 0 是 99.0%，square 变换 97–99.5%）。CPU 4 格 × flip-TTA 中位 90 ms，可接受。
- **新增 src/foodcls/tray.py（180 行）**：常量 TRAY_ROWS/COLS=2、TRAY_PAD=0.04、TRAY_MIN_PROB=0.30、TRAY_OTHER_FLOOR=0.35、TRAY_ALTERNATIVES=3；三张 41 项表（PLATE_* 并上 CN_MENU_*，rice 也在内）；CORNER_LABELS 四角中文；cell_boxes / read_cells（off_menu = other ≥ 0.35 且高于最佳命名类；confident = 非 off_menu 且 top ≥ 0.30）/ tray_parts / tray_note。复用 cn241_22_pre，不新增权重。
- **app.py**：infer_tray（四格 crop + flip 各一份，一次 batch 进 cn 头，softmax/T 后按格 max）+ tray_payload（parts 标 cuisine=canteen、带 cell/corner，合计走 plate_totals 但表换成 TRAY_* 所以 rice 能算）+ 端点 POST /api/tray/predict、GET /api/tray/predict_sample、POST /api/tray/total（回传 cell/corner）、/api/tray/samples、/api/tray/sample_image，health 六个 tray 字段。三处修补：_packaging_scope 无单菜头时早退返回 {"in_scope": None, "reason": "no single-dish head loaded"}（原来抛 IndexError）；tray/total 保留格子归属；feedback mode 白名单与 _find_sample root 加 tray。
- **前端**：第五个标签「分格托盘 · 逐格识别」（#modeTray）；predictTrayFile/Sample、trayCellRow（每格一张卡：角标 + 菜名 + 后验 + 小/常规/大份 + 克数输入 + 该格热量；没认出的格子给候选并标「这一格不参与合计」）、renderTray、recalcTray；克数/份量改动监听改成 partsOfMode()/recalcParts() 让 mixed 与 tray 共用；深链 ?tsample=；示例图库 data/splits/tray/（data/* 被 gitignore，不入库）。
- **真实托盘照实测（活服务 8000）**：米饭 94.8% 200–270 kcal / 番茄炒鸡蛋 76.8% 170–230 对；虾仁→农家小炒肉 79.3% 290–400、干煸豆角→包子 53.9% 260–430 错（虾仁不在 20 道菜单里；豆角训练域是盘装整条豆角，样本 727 张，与托盘里的碎豆粒摆盘不同）。整盘 920–1330 kcal 约 700 g。这是产品级的正确行为：清单外兜底 + 逐格可改克数，不是逐格全对。
- **测试与文档**：tests/test_tray_cells.py 15 个用例（格顺序 / pad 不跨肋 / off_menu 抢格 / 端点 400 / health 字段）+ test_feedback_split.py 新增 1 个（tray 纠正计 tray_needs_crop，CSV 没有格坐标不能直接进单菜类；build_feedback_split.py 里 mode == "tray" 显式计数而不是记成 unknown_mode）。全量 141 passed（pytest，约 10 s）；python -m unittest discover -s tests 123 个、约 2.7 s。README §6 新增「分格托盘模式」整段并把「四个模式」改成五个；docs/复现路径.md 的 # 125 passed 改 # 141 passed；results/figures/{demo_tray,tray_cells}.png 入库；删掉 scripts/_analyze_other.py 与 _dbg_other.py 两个 2026-11-16 的未跟踪旧草稿。
- **提交**：ad4981c「Add a four-cell tray tab that reads each compartment on its own」（8 文件 +804/−25：tray.py、app.py、index.html、test_tray_cells.py、README、demo_screenshot.ps1、两张图）。
## 27. 第二十四轮：混合餐盘头换成 41 类（加米饭）+ 分格托盘布局 + 整帧与四格合并（2026-12-14）

- **动机**：用户要求「只训练和改进混合餐盘部分，其它不用动，最好能识别饭盒 / 分格餐盘」。上一轮的分格托盘标签是另开第五个标签用 22 路食堂头逐格判，而「混合餐盘」这个标签本身仍是 40 类整图 sigmoid——真实四格托盘照进去只回一样（tomato_egg 0.79）。所以这一轮动的是混合盘自己的头与合成器。
- **类别表加第 41 类（米饭）**：`plate_classes.py` 新增 `MENU_CLASS_NAMES = WESTERN_CLASS_NAMES + CN_MENU_NAMES`（41 项，`MENU_ZH` / `MENU_KCAL_PER_100G` / `MENU_PORTION_G` 用 `{**PLATE_*, **CN_MENU_*}` 合并），**前 40 项与旧 `PLATE_CLASS_NAMES` 逐项相同**（实测 `PLATE_CLASS_NAMES == MENU_CLASS_NAMES[:40]` 为 True，`PLATE_CUISINE['rice'] == 'canteen'`），所以一个 loader 同时服务 40 类和 41 类权重，旧 plate40 权重不作废。加米饭的理由是四格食堂托盘永远有一格米饭，旧头没有这个类，只能把白米饭判成包子或冰淇淋。
- **合成器加「分格托盘」布局（v2 的关键）**：`mixed.py` 原有两种布局（45% 斜切/三扇区掩膜羽化、55% 一大块主菜上加 6%–35% 椭圆贴片），从没见过「格子」这个结构。新增 `compose_tray()`：`TRAY_GRIDS = ((2,2),(1,3),(3,1),(2,1),(1,2))`、圆角外框 `_rounded_mask()`、按行列切格 `_cell_rects()`、格内 cover 缩放 U(1.0,1.12) 后随机偏移裁切 `_cover_rect()`；margin U(0.02,0.06)、肋宽 U(0.016,0.034)、圆角 U(0.04,0.10)，一格一样菜、允许留空格（50% 取更大网格），空格也要画肋（`grid & ~hollow & ~cells` 上做 MinFilter 内阴影，塑料乘 0.90）。`build_composite` 改三分布局：`TRAY_LAYOUT_SHARE = 0.5` 走托盘，其余 45% 斜切、55% 贴片；`SINGLE_MIX` 从 (0.35,0.45,0.20) 改成 **(0.25,0.35,0.28,0.12)**（1/2/3/4 样），`MixedPlateDataset` 的 sizes 默认 (1,2,3,4)。
- **训练池扩到 29,528**：西餐 `splits/train` 12,000 + 食堂 `cn241_22/train` 21 道 17,528（**只有 cn241_22 这个划分带 rice，train 811 / val 90 / test 66**；other_cn 桶 2,088 张不进拼盘，否则一张糊图会被当成「一样菜」）。`train_mixed.py` 新增 `--classes menu`（`CN_SPLIT = {'plate': 'cn241_21', 'menu': 'cn241_22'}`，`--cn-root` 默认按 classes 派）、`cn_class_list()` / `cn_root_for()` / `names_for_width()`；`evaluate_plates` 首行改 `names_for_width(num_classes)`（原来 `class_list('plate')` 只有 40 名，与 41 宽 probs 不符）；表格写 `results/tables/mixed_plate_menu.json`；新增 `tray_met` 评估块（200 个三到四样托盘盘，`sizes=(3,4) probs=(0.5,0.5) seed=2024`）。`plate_prior.py` 的 `default_names` 改成 >40 时用 MENU 表（否则 41 类时 prior 永远抽不到米饭）。
- **41 行头从前 40 行继承**：`--init-ckpt results/runs/resnet18_multilabel_plate40/best.pt` 热启动（copied 122 tensors，`fc.weight/fc.bias` 前 40 行覆盖、第 41 行从零学），只解冻最后阶段，batch 32、lr head 1e-3 / backbone 1e-4、CosineAnnealing、AMP，约 270 s/epoch。
- **训练四次崩溃与修法**（全部落在 scripts/train_mixed.py / src/foodcls/mixed.py）：① **OOM**：`compose_tray` 里 `rng.normal(0, 6.0, (256,256,3))` 默认 float64 = 1.5 MiB 瞬态 × 4 worker，本机 free 只剩 4,279 MB 时直接 `numpy ArrayMemoryError` → 改 `rng.standard_normal((size,size,3), dtype=np.float32) * 6.0`（塑料噪声同理）；② **评估子进程 MemoryError**：`evaluate_plates` 的 DataLoader worker 把 PIL 图 pickle 进子进程时 `Image.tobytes()` 崩、父进程报 `EOFError: Ran out of input` → 评估与 `evaluate_single` 一律 `workers=0`；③ **共享内存映射**：`RuntimeError: Couldn't open shared file mapping ... error code 1455`（pin_memory + prefetch_factor=2 × 4 worker × 64×3×224×224 = 38 MB batch）→ `pin_memory=False`、`prefetch_factor=1`；④ 另两次是 worker 数 2 时静默死锁与 workers 0 太慢（19 分钟不出一个 epoch），最终用 **batch 32 + workers 3**。
- **收敛与选型**：tray 目录 5 epoch 记 F1 55.99 / 56.90 / 58.04 / 57.91 / 58.41（第五次崩溃前），从它的 last.pt 再续 5 epoch 得 **tray2：1 56.80 / 2 57.59 / 3 58.54 / 4 59.02 / 5 59.80（best_epoch 5，thr 0.40）**；第三次续 3 epoch（tray3）是 55.77 / 56.33 / 58.21 且阈值被推到 0.50–0.65（precision 换 recall 的过拟合迹象）→ 判为无增益、job_kill。**部署头锁 results/runs/resnet18_multilabel_plate41_tray2/best.pt**（44,872,139 B，41 class_thresholds 0.15–0.82）。
- **评测对比（同一批 1,200 盘：西餐 600 + 食堂 600）**：plate40 全局 0.35 → F1 54.54 / 整盘 10.9 / 每盘 1.88；plate41_tray2 全局 0.40 → **F1 59.80 / 整盘 17.33 / 每盘 2.01**；逐类后 57.43 / 63.63（plate40 是 54.14 / 56.44）；三到四样托盘盘 F1 **56.92 / 58.85（eval 脚本口径）**、整盘 4.50 / 5.33、每盘 2.42 / 2.79——**plate40 的 results.json 里没有 tray_plates 这一项**（旧跑没测过四格场景）。单菜能力没牺牲：test top-1 87.54（旧 87.62）、食堂 82.44（旧 82.09）。真实照旁证：42.57（旧 44.00）。
- **整帧 + 四格合并（`merge_cell_parts`，最后决定上线）**：整帧先读一遍，再把 2×2 四格各读一遍（每格朝**外**扩 4% 帧宽高，保住塑料肋——紧裁切实测 1.6× zoom 掉 6 个点），一次前向 5 张。合并规则 A/B 在六个集合上扫（tray3-4 200 盘 / west2-3 200 / cn2-3 200 / 17 张烘焙画廊 / 西餐单菜 300 / 食堂单菜 300，缓存 results/_mergecache.pkl）：**「整帧 ≥2 样 且 格 top-1 过 0.55 且过自身阈值，才以格为准 + 补回整帧 ≥0.90 的样」是唯一在六个集合上都无回归的形状**；无条件把格并进整帧会拉低画廊与 cn2-3（max 池化在 2–3 样西餐盘上市 2.3%）。实测 tray3-4 整盘 6.5 → **14.5%**、菜召回 51.4 → 53.6、每盘 2.71 → 2.78；17 张画廊 11.8 → **35.3%**（整盘正确 2/17 → 5/17）；单菜 76.7 / 74.3 零变化。bar 0.45 会虚构、0.62 画廊掉答案、0.70 托盘掉点，取 **0.55**。
- **app.py 与前端接线**：`_mixed_tables` 三分支（20 / 40 / 41），`mixed_payload` 的 cuisine 从 `part in CN_CLASS_NAMES` 改成 `PLATE_CUISINE.get(..., 'western')`（否则 rice 会被记成西餐）、新增 `max_parts` 与 `cell_merge` 键与一段「整张和四格各读一遍」的 note；新增 `infer_mixed_cells()`；两个端点 `/api/mixed/predict` 与 `/api/mixed/predict_sample` 改走它。前端 `maxPartsText(data)` 从 payload 读上限（旧 payload 回退 3），两处硬编码「最多 3 样」都改掉。`DEFAULT_MIXED_CKPT` 与 start_demo.ps1 / start_public.ps1 / package_demo.ps1 全部切到 tray2（打包候选顺序 tray2 → plate40 → aug）。
- **延迟**：474×355 整帧 10.2 ms → 加四格 21.2 ms；1707×1280 25.1 → 103.3 ms（一次前向 5 张，GPU）。
- **测试**：tests/test_mixed_plate.py 新增 `CellMergeTest` 6 例（单数组不进格 / 两侧 ≥2 样才接管 / part 报自己那次的分数 / 单菜盘不进格 / 格子全低于 bar 时不动）与 41 类用例 4 个（menu 表、rice 的 cuisine、四样出 4 parts + max_parts 4、/api/mixed/total 收 rice）。全量 **150 passed, 1 warning in 10.45s**（唯一 warning 是 StarletteDeprecationWarning httpx/httpx2）。
- **真实四格托盘照（data/splits/tray/real_tray_4cells.jpg）**：整帧给 tomato_egg 0.970 + braised_chicken 0.664；四格 top-1 是 rice 0.988 / farmhouse_pork 0.671 / braised_chicken 0.438 / farmhouse_pork 0.400；合并后 **rice 0.988 + farmhouse_pork 0.671 + tomato_egg 0.970**，777 kcal（660–900）/ 550 g，四格里对两格。虾仁→农家小炒肉、干煸豆角→黄焖鸡是结构性错法（前者不在菜单，后者的训练样本是盘装整条豆角），与上一轮 tray 标签的诊断一致，产品上靠「清单外兜底 + 逐格可编辑克数」兜。
- **README 改 41 类口径**：§5.3 整节重写（41 个 sigmoid、前 40 位对齐、训练池 29,528、v2 布局、MAX_PARTS 4、四格合并 bar/base_keep 与延迟代价、选择泄漏口径改正、17 张画廊合并后 5/17 并点名 mix_04）、训练命令段改 `--classes menu` 与 1/2/3/4 = 25/35/28/12、指标表整张替换成实测 41 类数字、目录树与 UI / 分发包零散字样同步。
- **提交**：见下方 git log（41 类头 + 分格托盘布局 + 四格合并 + 测试 + README + HANDOFF/HISTORY）。
## 28. 第二十五轮：混合餐盘的「清单外中餐不硬套西餐名」守门（2026-12-14）

- **动机**：第二十四轮把混合盘头换成 41 类并加上整帧 + 四格合并之后，重新对 11 张演示镜头跑 scripts/check_demo_shots.py，漂移 7 处。最难看的一条是 08 麻婆豆腐：整帧自己就给披萨 0.754 + 甜甜圈 0.266（都过了各自阈值），四格再把分数放大到 98.5% / 98.3%，页面显示「披萨 + 热狗、851 kcal」——一份清单外的中餐被硬套成两样西餐。07 京酱肉丝与 09 北京烤鸭则是相反的毛病：tray2 的逐类阈值（0.41 / 0.82）比 plate40 高很多，整帧分数再也过不了线，直接变空。
- **先排除的两个嫌疑**：① 换头？不是。results/_shot_head_cmp.py 用 plate40 头与 tray2 头跑同一批 11 张，**整帧输出逐字相同**，漂移全部来自四格合并。② 域头能不能当开关？results/_domain_guard.py 在六集上把它当「域概率低于阈值就删西餐 part」的守门试：tray3-4 零收益，西餐盘整盘 17.0 → 16.0、召回 57.3 → 51.2，西餐单菜 76.7 → 63.7——**严重伤西餐，弃用**（与 HISTORY §26 记的「域概率当开关已否」同因：被拒食堂照与西餐照的域概率重叠）。
- **真正能用的信号是 other_cn 桶**：食堂 22 路头本来就有一个「其它中餐」桶，意思是「是中式菜但不在这份清单里」。清单外的麻婆豆腐在六视图融合后验上是 **0.9997**，而真实四格托盘只有 0.9829、纯西餐盘几乎为 0。于是规则定为：**四格合并之后，若 other_cn ≥ 0.99，就把结果里的西餐部分全部删掉、食堂部分保留**（`without_offlist`，`CELL_MERGE_OFFLIST = 0.99`）；删空就返回空列表，note 改成「更像清单外的中餐，切到单菜识别看近邻」。
- **为什么必须六视图而不是单视角**：同一批图用「只看中心 view」的 cn 头重算（results/_cnpost1.py），真实四格托盘的单视角 other_cn 是 **0.9954 → 会误伤**，六视图 0.9829 安全；反过来单视角在纯西餐盘上过 0.99 的比例是六视图的两倍。所以 `app.mixed_offlist_prob` 走的是 `analyse_cn` 的 fused 后验，不是 `views.max()`。
- **六集代价（results/_offlist_sweep.py + _offlist_verify.py，全部读缓存无前向）**：tray3-4 200 盘 exact 15.0 / 召回 55.3 / 每盘 2.63 **完全不动**；食堂盘 26.5 / 64.1 / 1.98 不动；17 张烘焙画廊 35.3 / 67.6 / 2.00 不动；食堂单菜 74.3 / 88.7 不动；**西餐盘 17.0 → 16.5 整盘、召回 58.8 → 55.4；西餐单菜 76.7 → 76.0**（同一道规则也会误删极少数真西餐盘上的近类，刻意换的）。阈值 0.98 / 0.97 会让西餐盘掉 2–4 点召回，所以锁 0.99。
- **11 张演示镜头复测（活服务 + 离线两路一致）**：08 从 [披萨 0.985, 热狗 0.983] / 851 kcal → **parts [] / 0 kcal**；10 西式拼盘仍是 [薯条 0.887, 糖醋排骨 0.712, 汉堡 1.0] 1325 kcal / 450 g（offlist 0.9859 但食堂部分留下、西餐部分本来就在整帧里，行为不变）；11 食堂拼盘 [辣子鸡 0.752, 干煸豆角 0.924] 600 kcal / 300 g 不变；04 包子 [包子 0.994] 345 kcal / 150 g 不变。真实四格托盘照 offlist 0.9829 不触发，仍是米饭 0.988 + 农家小炒肉 0.671 + 西红柿炒鸡蛋 0.97、777 kcal / 550 g。
- **代码落地**：`src/foodcls/mixed.py` 新增 `without_offlist()` 与常量 `CELL_MERGE_OFFLIST`，`merge_cell_parts` 两个返回点都过它；`src/foodcls/app.py` 新增 `mixed_offlist_prob()`（无 cn 头返回 None）、`mixed_payload` 新增 `offlist_prob` 形参与 `offlist_prob` 键、note 新增「清单外」分支，两个端点都接上（predict 走线程池算它，sample 直接算）。
- **测试**：tests/test_mixed_plate.py 的 CellMergeTest 新增 4 例——清单外删西餐（且 0.98 不删）、0.995 时保留食堂 part、None 时不删且 payload 的 offlist_prob 为 None、没有 cn 头时返回 None。全量 **156 passed, 1 warning in 9.56s**。
- **文档**：README §5.3 新增两条（守门规则与为何六视图）；HANDOFF 表格 ② 行、服务 job、测试数、契约段（新增清单外守门一行）、复现命令同步；docs/演示视频分镜.md 与 docs/现场演示步骤.md 里 08 镜头的数字已过期（现在是空），留待下一轮统一重核（演示视频仍由用户自录）。
## 29. 第二十六轮：页面恢复 Top-3 菜品与热量区间 + 论文同步 41 类/集成/守门（2026-12-14）

- **需求**：用户要求页面展示 Top-3 菜品及热量区间并同步论文。
- **根因**：`topk_with_calories` 的 `MIN_TOP_CONF=0.10` 把高置信样例的后两名过滤掉，所以旧截图一直只显示 TOP 1。
- **改法**：`src/foodcls/calorie.py` 的 `topk_with_calories(..., min_conf=MIN_TOP_CONF)` 可传阈值；`src/foodcls/app.py` payload 的 cn/wide/single 三路传 `min_conf=0.0`（被接受回答永远 3 条），对 `not in_scope` 的结果仍按 `prob >= MIN_TOP_CONF` 过滤噪声（被拒识照片最高分不过 10% 时不列候选，空则 weight_source="portion"）；前端 `renderResults` 四档标签（较高置信 / 低置信·区间已放宽 / 概率很低·仅作参考 / 仅供参考）；README §5.7 文案同步。
- **测试**：新增 `test_min_conf_zero_keeps_runner_ups`、`test_confident_answer_still_lists_three_cards`、`test_refusal_keeps_noise_out_of_the_cards`；**159 passed, 1 warning in 7.37 s**。
- **活服务**：重启 job `pwsh-b49f5f52d5484a43`；`/api/cn/predict_sample?name=tomato_egg__0000.jpg` top3 3 条（0.9724 / 0.0048 / 0.0023），`hot_sour_potato__0000.jpg` 3 条；`/api/predict_sample?name=train_2-of-00008_1101544_ccp.jpg` 3 条。`scripts/check_demo_shots.py` 11 张 × 4 标签 all match（先因拒识图多出低概率卡片漂移，加 `not in_scope` 过滤后恢复）。
- **论文同步**：`paper/sections/06_baseline.tex` Deployed Interface 改为五模型集成 T=0.63（test 94.4%，ECE 0.015）、食堂 22 路（top-1 80.5% / top-5 98.1%）、41 类混合头、2×2 分格托盘、被接受结果三张卡 + <10% 标极低置信 + 拒识 10% 噪声底。`06_experiments.tex` 新增 §VI.F Mixed Plates and Trays：41 类 1,200 盘西餐 P/R/F1 62.6/51.8/56.7（exact 15.8）、食堂 68.4/58.2/62.9（exact 18.8），40 类对照 39.8/49.2/39.1（tray exact 0.7），三到四样盘 F1 58.8 / exact 5.3；合并（整帧与格均 ≥2 样、格 top-1 ≥0.55 且过类阈值、整帧 ≥0.90 补回）在 200 张托盘 exact 6.5→15.0、召回 51.4→55.5，17 张画廊 11.8→35.3；清单外守门（other_cn ≥0.99）托盘 15.0→15.0、西餐盘 exact 17.0→16.5、召回 57.3→53.9、西餐单菜 76.7→76.0。Negative Results / Discussion / Conclusion 精简约 20 行，保持 PDF 9 页。
- **数字宏**：`scripts/make_paper_numbers.py` 新增读 cn241_22_pre.json / ensemble_calibration.json / mixed_plate_menu.json / mixed_plate40.json / mixed_merge_guard.json，生成 `\cnTwentyTwo*` `\ens*` `\mix*` `\tray*` `\merge*` `\guard*` 宏；新表 `results/tables/mixed_merge_guard.json`（由 `results/_mk_merge_guard_json.py` 从缓存算）。
- **图**：`results/figures/demo_cn.png` 用 `scripts/demo_screenshot.ps1 -Mode cn -Sample hot_sour_potato__0000.jpg -Height 1160`（临时端口 8011）重拍为当前三卡界面（99.0% / 0.1% / 0.1%），论文图宽 0.60\columnwidth。
- **提交**：6ae28f7（Top-3 卡片 + 论文同步 + 新表 + 新图），已 push；本记录与 HANDOFF 为后续文档提交。
## 30. 第二十七轮：双击 cmd 一键启动演示服务并自动打开浏览器（2026-12-14）

- **需求**：用户要求「请给我完整演示的步骤，让我直接可以通过cmd文件开启」。
- **改动**：重写 `启动网页演示.cmd`——先 `curl.exe -s http://127.0.0.1:8000/api/health | findstr /C:"\"ok\":true"` 探测，服务已在跑就直接 `start "" http://127.0.0.1:8000` 并退出；端口被别的程序占用则立即报错，不干等；否则 `start "FoodDemo Server (keep this window open)" powershell -NoProfile -ExecutionPolicy Bypass -NoExit -File scripts\start_demo.ps1 -Port 8000` 在新窗口起服务，再轮询 health 最多 150 秒，就绪后自动打开默认浏览器，失败 pause。等待用 `ping` 不用 `timeout`（输入被重定向时 timeout 直接报错）；echo 文案保持纯 ASCII，避免 5.1 控制台编码问题。
- **文档**：`docs/现场演示步骤.md` §1.1（新窗口标题、自动开浏览器、已在跑直接开、150 秒失败提示）、§5 翻车表、§7 清单第一条同步。
- **验证**：`cmd /c 启动网页演示.cmd` 两分支实测——已运行分支 exit 0 并打开浏览器；杀掉原 job 后冷启动分支成功，health `{"ok":true,...}`，新服务 pid 25888（`E:\项目作业\.venv\Scripts\python.exe -m foodcls.app`），msedge 收到打开请求；`python -m pytest tests -q` → **159 passed, 1 warning in 10.71s**。
- **提交**：fc1c5df（`启动网页演示.cmd` + `docs/现场演示步骤.md`），已 push；本记录与 HANDOFF 为后续文档提交。

## 31. 第二十八轮：混合餐盘区域复核修复（2026-12-14）

- **起因**：用户反馈两张真实拼盘误判——图一明显是薯条混合鸡翅却只报食堂糖醋排骨 49.8%，图二明显是牛排+薯条却只报牛排 100%。用截图紧裁复现：图一整帧只有 sweet_sour_ribs .543，单菜区域 top 是 fries .994 / chicken_wings .565；图二整帧有 steak .996 / grilled_salmon .686 / french_fries .516，但 2×2 四格合并把结果换成 rice .858 + waffles .839 + steak .967。
- **改动**：`src/foodcls/mixed.py` 新增 `REGION_BAR=0.55`、`REGION_KEEP=0.90`、`REGION_WEAK_BASE=0.65` 与 `refine_with_region_parts`（区域候选去重后至少 2 类，且至少一类与当前结果重合或当前结果只有 1 样且 prob<0.65 才接管；区域票≥0.90 的当前样保留，最多 4 样）；`src/foodcls/app.py` 新增 `infer_mixed_regions`（单菜五模型集成对整图+上/下/左/右半图各取 top-1≥0.55，按类取 max）并接入 `mixed_payload`、`/api/mixed/predict_sample` 与 `/api/mixed/predict`，响应新增 `region_merge` 与对应 note；四格合并与 `/api/tray/predict` 未改。
- **测试**：`tests/test_mixed_plate.py` 新增 `RegionRefinementTest` 6 个用例；`python -m pytest tests -q` → **165 passed, 1 warning in 6.64 s**（results/_pytest_region_final.log）。
- **验证**：17 张示例盘平均 F1 base .590 / merged .694 / refined .708，整盘正确 2 / 5 / 6；8 张真实托盘（41 类管线）P/R/F1 0.364/0.400/0.381 → 0.455/0.500/0.476（空盘 005/007 仍有误报）；截图紧裁图一 fries .994 + wings .565、图二 fries .968 + steak .932；用户反馈原图 20261214-220113 / 20261214-221142 均返回 fries+steak（.974/.957 与 .991/.934）；重启服务（pid 3948，health ok / mixed 41 / cn 21）后复测图一 1.04 s、图二 0.36 s，real_tray 0.31 s 仍是 rice .988 / farmhouse_pork .671 / tomato_egg .97。
- **演示基线**：`scripts/check_demo_shots.py --update` 只有 10_mixed_burger_fries 漂移（汉堡 .887→.995、plate_kcal 1520→1040），更新后 11 shots match；docs/现场演示步骤.md 与 docs/演示视频分镜.md 的 10 号镜头改为成功案例（汉堡 99.5 + 薯条 74.4 = 770–1040 kcal / 300 g），README §5.3 补区域复核规则与真实盘数字。
- **提交**：1af59a6（7 files +216/−18，push origin/main）。

## 32. 第二十九轮：区域复核加整帧置信守卫，守住单菜与真实拼盘（2026-12-14）

- **起因**：用户反馈「目前其它的测试集也出现过类似的问题，请帮我提高它们的识别率」。第二十八轮区域复核在 300 张西餐单菜（west_single）上把高置信炒饭等单菜用半图窗口拆成多道菜：F1/整盘正确从 base 83.90/76.00 跌到 81.43/67.33；同时离单守门在 80 张真实食堂照拼盘上把 6 盘西餐盘误删（off≥0.99），让 base F1 掉到 41.97。
- **离线选型**（`results/_eval_region_v2.py`、`_eval_region_v3.py`、`_eval_region_v4.py`、`_eval_region_v4b.py`，日志同名 .log）：测试跳过高置信单样、弱原判区域 top 同类不拆、整帧单菜 top-1 置信门（whole_lim）。whole_lim=0.40/0.50/0.60/0.70/0.80 的 micro-exact 为 45.57/45.49/45.64/45.72/45.64；为保住真实牛排+薯条反馈原图 20261214-220113（整帧单菜 top-1=0.919，混合头只报牛排 0.999），最终取 0.95：tray34 62.11/15.00、west23 62.88/22.50、cn23 68.58/26.50、gallery 71.64/35.29、west_single 84.05/74.00、cn_single 83.12/74.33、real80 56.10/12.50，micro-exact 45.41（不加守卫 44.02）。
- **改动**：`src/foodcls/mixed.py` 新增 `REGION_WHOLE_BAR=0.95`，`refine_with_region_parts` 增加 `whole_confidence` / `whole_bar` 参数；单样 ≥0.65 且整帧单菜置信 ≥0.95 时返回 None，弱原判（<0.65）且区域 top 类 == 原判类也返回 None。`src/foodcls/app.py` 的 `infer_mixed_regions` 改为同时返回整帧 top-1 置信，`mixed_payload` 新增 `region_whole_prob` 并在 `/api/mixed/predict` 与 `mixed_predict_sample` 接线。
- **测试**：RegionRefinementTest 9 例（新增 3 例：高置信单菜不拆、整帧 0.919 仍可补薯条、弱原判区域 top 同类不拆）；`python -m pytest tests -q` → **169 passed, 1 warning in 11.53s**（results/_pytest_v4b.log）。
- **验证**：重启服务（pid 4116，health ok / mixed 41 / cn 21）；活服务实测截图紧裁 鸡翅+薯条 fries .994 + chicken_wings .565，牛排+薯条 fries .968 + steak .932；反馈原图 20261214-220113 fries .974 + steak .957、20261214-221142 steak .991 + fries .934；demo 10 汉堡 .995 + 薯条 .744（region_merge True），demo 11、real_tray 不变；`scripts/check_demo_shots.py` 11 shots match。
- **未修**：离单守门（other_cn≥0.99 删西餐）在真实西餐盘上的误删仍是 80 真实盘上的主要损失（6 盘）；OOD 中餐探针表明不能简单按 wide top-1 放宽，本轮未改守门。
- **提交**：0e7b21b（app.py / mixed.py / tests / README.md）；本记录与 HANDOFF 为后续文档提交。

## 33. 第三十轮：删除网页分享入口并同步报告、截图与提交材料（2026-12-15）

- **起因**：用户要求删除网页里的分享入口功能，并同步项目报告等，确保相关内容不再出现。
- **代码**：`src/foodcls/static/index.html` 删除页头分享块、样式与轮询脚本（保留 service worker 注册）；`src/foodcls/app.py` 删除分享用接口及相关函数、常量和导入；`requirements.txt/lock` 去掉分享图依赖；删除对应测试文件；`scripts/start_demo.ps1` 去掉分享图选项与生成逻辑，四个隧道脚本去掉分享链接文件写入与提示；`启动公网演示.cmd` 保留并只打印隧道地址；`scripts/package_demo.ps1` 文案改为使用隧道链接。
- **文档**：README.md、scripts/README_template.md、docs/现场演示步骤.md、docs/永久公网地址.md 删除分享入口相关章节/条目；docs/HISTORY.md 清理旧轮次中相关表述；docs/演示视频分镜.md 未含相关内容。
- **截图与报告**：删除旧 demo 图 11 张与分享专用图 3 张；用 8000 端口重拍 5 张图（01 凯撒沙拉 99.2% + 220–300 kcal；02 薯条 99.3% + 鸡翅 73.7% = 630–840 kcal；03 米饭 94.8 / 农家小炒肉 79.3 / 西红柿炒鸡蛋 76.8 / 包子 53.9，920–1330 kcal；04 东坡肉 78.8% + 510–690 kcal，替换自带水印的麻婆豆腐样图；05 酸辣土豆丝 99.0% + 150–210 kcal）作为 results/figures/01..05_*.png，并用 05 图更新 demo_cn.png 与论文图；重新生成 docs/4分钟汇报PPT.pptx（8 页、overflow 0）与 PDF，同步测试数 169、打包 330 MB、混合盘 F1 59.8；重建 paper/main.pdf 仍 9 页。
- **提交材料**：同步 submission/02_code（含 test_qr_lan.py 删除、app/index/ps1/requirements/scripts 更新）、01_paper、03_results tables、04_demo（5 张新截图、现场演示步骤.md、现场演示稿与操作步骤.docx、11 张演示图）；重建 E:\项目作业\LiXinZe_202400390048_CourseProject.zip（353,178,344 B，301 项，sha256 40f3b8e7bb18aa29fc990202510d96f61f02c94fb7ad659f2d4f2db26d75c10e）与 LiXinZe_202400390048_CourseProject_no_weights.zip（20,199,971 B，293 项，sha256 b21839b315082dc6e93db3bd67fea239cc440cdb6b0559fdc4fc034fb9ff079c）；扫描 submission 文本与 docx/pptx XML 均无相关词。
- **验证**：`PYTHONPATH=src python -m pytest tests -q` → **169 passed, 1 warning in 7.44s**；`scripts/check_demo_shots.py` → all 11 shots match；活服务 health ok（ensemble 5 / T=0.63，mixed 41，tray 41，wide 116，cn 21，cn_threshold 0.4088，cn_temperature 0.7745）；6 个 ps1 Parser 检查 bad=0。
- **提交**：ab34cfd（40 files changed, +43/−277，含 5 张新图）；本记录与 HANDOFF 为后续文档提交。

## 34. 第三十一轮：删除独立移动端工程及相关文档（2026-12-15）

- **起因**：用户要求把独立移动端工程也删除，并确保项目、报告与提交材料中不再出现相关内容。
- **删除**：删除该端独立工程目录（10 个文件）与对应上手指南文档；`scripts/package_demo.ps1` 去掉移动端工程打包块与 README 说明；`src/foodcls/app.py` 删除 CORS 注释中的移动端引用（保留 CORSMiddleware）。
- **同步**：README.md、scripts/README_template.md 删除目录树条目、6.3 移动端整节（README 原 6.4 演示视频顺延为 6.3）、package_demo 说明中的移动端工程/步骤；HANDOFF.md 删除移动端待办与文档地图条目；docs/永久公网地址.md 删除移动端相关说明与列项，公共注意事项重编号；docs/HISTORY.md 清理旧文中的移动端部署表述。测试 169 passed；scripts/check_demo_shots.py 11 shots match；6 个 ps1 Parser bad=0；submit 文本扫描无相关词命中。
- **报告与打包**：docs/4分钟汇报PPT.pptx/PDF、现场演示稿与操作步骤.docx、paper/main.pdf 的 XML/文本扫描本就不含相关内容，无需重渲染；重新执行 `scripts/package_demo.ps1` → `dist/FoodDemo.zip` 330.3 MB / 280 项（无移动端目录，zip 文本扫描无命中）；同步 submission/02_code 的 app.py、package_demo.ps1、README_template.md 并重建提交包：CourseProject.zip 353,177,422 B / 301 项 sha256 a9738ef692dca81c3d9588a3b7fb246d28f4c34e294c82d9da7b14489692f15a，no_weights.zip 20,199,049 B / 293 项 sha256 84b8cb57724958d7308196241a42d0e52ec69d0b8ca41d0f0b7e6c1a7f29a6ef。
- **提交**：4dbf70f（18 files changed, +28/−647，含删除移动端工程与上手指南）；本记录与 HANDOFF 为后续文档提交。
