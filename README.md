# 小番茄成熟度鉴别（Cherry Tomato Ripeness Classification & Detection）

`water_meter_recognition` 的后续视觉项目，面向温室/分拣场景下的小番茄（圣女果）成熟度自动鉴别。项目采用**双路线并行对比**设计：
- **路线 1（传统视觉 Baseline）**：Lab 光照归一化 + 中心椭圆 ROI + 去高光滤波 + 68 维 Lab/HSV 颜色特征 + 机器学习分类器（LogisticRegression / RandomForest / RBF-SVM）
- **路线 2（深度学习主方案）**：基于 Ultralytics **YOLO11n** 的端到端整图小番茄定位、成熟度分级与整图成熟占比统计

---

## 当前项目进度与后续规划

### 已完成（Milestone 1：数据管线 + 双路线 Baseline 跑通）
- [x] 项目工程架构与本地 **CUDA GPU 训练环境**配置（RTX 4060 Laptop 8GB + PyTorch 2.11.0+cu128 + Ultralytics 8.4）
- [x] **Laboro Tomato 小番茄专用子集**（`laboro_little`，362 张高清温室实拍图 / 6,867 颗小番茄）下载、完整性校验与 EDA 分析
- [x] COCO → **YOLO 检测/分割格式转换脚本**（`src/data/prepare_yolo.py`）与**单果批量裁剪脚本**（`src/data/crop_single_fruits.py`）
- [x] **路线 1（传统 Lab/HSV 颜色特征 + ML）**：单果验证集 Accuracy **95.03%**、Macro-F1 **91.80%**
- [x] **路线 2（YOLO11n 端到端整图检测）**：验证集 **mAP@0.5 = 83.11%**、**mAP@0.5:0.95 = 67.32%**（超越官方 Mask R-CNN 基线 `62.7%`）
- [x] 验证集 73 张整图预测可视化（含每图成熟度计数与成熟占比 HUD）

### 后续待跟进（Milestone 2：精度进阶 + 消融实验 + 交互演示）
- [ ] **模型升级与实例分割对比**：训练 `YOLO11s` 与 `YOLO11n-seg`（利用已有 polygon 掩膜），探索**“掩膜分割 + 果面红区占比量化”**融合校验
- [ ] **系统消融与困难场景鲁棒性评测**（`src/eval/`）：对比 `hsv_h` 增强开关、CLAHE 光照归一化开关、以及模拟暗光/强反光/模糊场景的性能衰减
- [ ] **Streamlit 交互式演示界面**（`src/app/`）：支持上传本地/手机实拍小番茄图片，实时输出检测框、各成熟度统计图表与采摘建议
- [ ] **跨场景实测与技术汇报材料**（`docs/`）：用真实自拍图/外部数据集（如 TomatOD）测试泛化能力，整理汇报 PPT

---

## 一、数据集与 EDA 分析（Laboro Tomato `laboro_little`）

成熟度分级标准沿用 Laboro.AI 农业标注规范（按果面红色占比划分）：

| 类别 ID | 标签 | 含义 | 果面红色占比 | 训练集实例 | 验证集实例 | 总体占比 |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| `0` | `l_green` | 未熟 / 青果 | 0% – 30% | 3,629 | 967 | **66.9%** |
| `1` | `l_half_ripened` | 半熟 / 转色期 | 30% – 89% | 805 | 215 | **14.9%** |
| `2` | `l_fully_ripened` | 全熟 / 红果 | ≥ 90% | 963 | 288 | **18.2%** |
| — | **合计** | 289 训 / 73 测（共 362 图） | — | **5,397** | **1,470** | **100%** |

> **关键发现**：数据集存在明显类别不均衡（青果占 ~67%，半熟果仅 ~15%），且温室成串遮挡密集（单图平均 19 颗，最多 126 颗）；`l_half_ripened` 涵盖黄绿、褐绿、橙黄到橙红，是最具挑战性的转色边界类别。

| 类别与目标尺寸分布 | 整图标注可视化（框 + 实例分割掩膜） |
| :---: | :---: |
| ![EDA 分布图](docs/assets/eda_distribution.png) | ![整图标注样例](docs/assets/eda_annotations.png) |

<details>
<summary>点击展开：裁剪后的单颗小番茄分类样例（用于路线 1 传统 CV Baseline）</summary>

![单果裁剪样例](docs/assets/eda_single_fruits.png)

</details>

---

## 二、路线 1：传统 CV 颜色特征 + 机器学习 Baseline

延续 `water_meter_recognition` 中的 Lab/HSV 思路，在 6,865 颗裁剪单果（Train 5,395 / Val 1,470）上提取 **68 维颜色特征**：
- Lab 亮度通道 CLAHE 温和光照归一化（抑制温室阴影与曝光差异）
- 中心椭圆 ROI 掩膜 + 内核/外环颜色差（屏蔽边角枝叶干扰，捕捉局部转色）
- 高光反光像素过滤 + Lab `a*`/`b*` 分位数、RGB 过红/过绿指数（ExR/ExG）、红/橙/绿像素占比、HSV 直方图

| 模型 | Accuracy | Macro-F1 | `l_green` F1 | `l_half_ripened` F1 | `l_fully_ripened` F1 | 训练耗时 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **LogisticRegression（最佳）** | **95.03%** | **91.80%** | 98.13% | 85.31% | 91.97% | 0.23s |
| RandomForest | 94.76% | 91.34% | 98.07% | 84.38% | 91.58% | 0.69s |
| SVM (RBF) | 94.63% | 90.98% | 98.13% | 83.22% | 91.60% | 1.13s |

| 三模型验证集混淆矩阵对比 | Top-15 特征重要性（RandomForest） |
| :---: | :---: |
| ![传统模型混淆矩阵](docs/assets/trad_confusion_matrix.png) | ![特征重要性](docs/assets/trad_feature_importance.png) |

---

## 三、路线 2：深度学习 YOLO11n 端到端检测

在 RTX 4060 Laptop GPU 上基于 `yolo11n.pt` 训练 60 epochs（`imgsz=640`，耗时 10.9 分钟）。针对成熟度任务特意将色调增强限制为 `hsv_h=0.005`，避免将转色期样本颜色偏移成其他类别。

### 1. 与官方基线对比（Laboro Tomato `laboro_little` 测试集，73 图 / 1,470 实例）

| 模型 | 模型大小 / 算力 | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | 推理耗时 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Mask R-CNN R50-FPN（Laboro.AI 官方基线） | 重型两阶段 / 4×V100 | — | — | — | 62.70% | — |
| **YOLO11n（本项目）** | **5.5 MB / 单卡 RTX 4060** | **80.29%** | **77.71%** | **83.11%** | **67.32%（+4.62）** | **1.4–5.8 ms/图** |

### 2. 各类别检测精度

| 类别 | 实例数 | AP@0.5 | AP@0.5:0.95 |
| :--- | :---: | :---: | :---: |
| `l_green`（未熟） | 967 | 86.26% | 68.95% |
| `l_half_ripened`（半熟） | 215 | 79.19% | 64.81% |
| `l_fully_ripened`（全熟） | 288 | 83.88% | 68.19% |

### 3. 整图检测效果与训练曲线

![YOLO11n 验证集整图预测 6 宫格](docs/assets/yolo11n_predictions_grid.png)

| 训练损失与 mAP 收敛曲线 | 归一化混淆矩阵 |
| :---: | :---: |
| ![YOLO11n 训练曲线](docs/assets/yolo11n_results.png) | ![YOLO11n 混淆矩阵](docs/assets/yolo11n_confusion_matrix.png) |

---

## 四、两条路线核心对比总结

1. **能力定位互补**：路线 1（传统 Lab/HSV 特征 + 线性分类器）在已知单果框前提下即可达 **95.03%** 准确率，具备极强可解释性与极低算力开销；路线 2（YOLO11n）解决了真实温室场景下**密集遮挡定位 + 成熟度鉴别 + 整图统计**的端到端难题。
2. **一致的误差瓶颈**：两条路线的混淆矩阵均指向 **`l_half_ripened`（半熟/转色期）** 为最易误判类别，主要与 `l_fully_ripened` 在 80%–90% 红色边界处产生交叉，这也为后续引入实例分割掩膜 + 红区比例定量校验提供了明确优化方向。

---

## 五、快速复现

### 1. 环境准备
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 安装 CUDA 版 PyTorch（以 CUDA 12.8 为例，按本机驱动调整）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

### 2. 数据准备与 EDA（需先将 `laboro_tomato_little.zip` 解压至 `data/raw/laboro_tomato/`）
```powershell
python -m src.data.eda
python -m src.data.prepare_yolo --task det
python -m src.data.crop_single_fruits
```

### 3. 运行双路线训练与评测
```powershell
# 路线 1：传统 Lab/HSV 颜色特征 + ML Baseline
python -m src.traditional.train_baseline

# 路线 2：YOLO11n 训练与整图预测可视化
python -m src.dl.train_yolo --model yolo11n.pt --epochs 60 --imgsz 640 --batch 16 --workers 2
python -m src.dl.predict_yolo --weights weights/yolo11n_cherry_best.pt
```

---

## 六、目录结构

```text
tomato_ripeness_classification/
├── configs/
│   └── cherry_tomato.yaml          # YOLO11 小番茄 3 分类数据配置
├── data/
│   ├── raw/laboro_tomato/          # 原始 Laboro Tomato COCO 数据集（git 忽略）
│   └── processed/
│       ├── yolo_cherry/            # 转换后的 YOLO 检测数据（git 忽略）
│       └── single_fruit/           # 裁剪出的 6,865 颗单果数据（git 忽略）
├── docs/
│   └── assets/                     # README 展示用精选图表
├── src/
│   ├── data/                       # common.py / eda.py / prepare_yolo.py / crop_single_fruits.py
│   ├── traditional/                # color_features.py / train_baseline.py
│   ├── dl/                         # train_yolo.py / predict_yolo.py
│   ├── eval/                       # [待跟进] 消融实验与困难场景鲁棒性评测
│   └── app/                        # [待跟进] Streamlit 交互式演示界面
├── weights/                        # 训练权重（git 忽略）
├── outputs/                        # 完整实验输出（git 忽略）
├── requirements.txt
└── README.md
```
