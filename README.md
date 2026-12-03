# 小番茄成熟度鉴别（Cherry Tomato Ripeness Classification & Detection）

`water_meter_recognition` 的后续视觉项目，面向温室/分拣场景下的小番茄（圣女果）成熟度自动鉴别。项目完成了从**数据探索、传统视觉基线、多模型深度学习（检测 + 实例分割）、掩膜-颜色物理双校验、消融与困难场景鲁棒性压测，到 Streamlit 交互式 Web 系统**的完整工程闭环。

---

## 项目完成进度总览

- [x] **数据管线与 EDA**：Laboro Tomato 小番茄专用子集（`laboro_little`，362 张高清温室图 / 6,867 颗实例），完成 COCO → YOLO 检测/分割转换与 6,865 颗单果批量裁剪
- [x] **路线 1（传统 Lab/HSV 颜色特征 + ML Baseline）**：Lab CLAHE + 中心椭圆 ROI + 去高光 + 68 维颜色特征，单果验证集 **Accuracy 95.03% / Macro-F1 91.80%**
- [x] **路线 2（深度学习三模型对比）**：本地 RTX 4060 训练 **`YOLO11n`**、**`YOLO11n-seg`** 与 **`YOLO11s`**，最高达到 **mAP@0.5 = 85.31% / mAP@0.5:0.95 = 71.51%**（超越官方 4×V100 Mask R-CNN 基线 `+8.81 AP`）
- [x] **创新融合（掩膜引导果面红区量化双校验）**：结合 `YOLO11n-seg` 实例掩膜计算纯果面红区占比与 Lab `a*` 连续成熟分（0–100%），全量验证集 YOLO-颜色一致率 **90.54%**，自动标记 ~9.5% 转色边界样本供人工复核
- [x] **消融实验与 A/B/C/D 困难场景鲁棒性压测**：量化验证 Lab 空间、椭圆 ROI、CLAHE 的贡献，并评测暗光 / 强反光 / 起雾模糊 / 强阴影四类温室退化场景下的精度保持率
- [x] **Streamlit 交互式 Web 演示系统**：支持三模型热切换、本地图片上传、实时检测/掩膜叠加、成熟度饼图、采摘建议与逐果 JSON 导出
- [x] **技术汇报 PPT**：10 页原生可编辑汇报演示文稿 [小番茄成熟度鉴别项目技术汇报.pptx](小番茄成熟度鉴别项目技术汇报.pptx)

---

## 一、数据集与 EDA 分析（Laboro Tomato `laboro_little`）

| 类别 ID | 标签 | 含义 | 果面红色占比 | 训练集实例 | 验证集实例 | 总体占比 |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| `0` | `l_green` | 未熟 / 青果 | 0% – 30% | 3,629 | 967 | **66.9%** |
| `1` | `l_half_ripened` | 半熟 / 转色期 | 30% – 89% | 805 | 215 | **14.9%** |
| `2` | `l_fully_ripened` | 全熟 / 红果 | ≥ 90% | 963 | 288 | **18.2%** |
| — | **合计** | 289 训 / 73 测（共 362 图） | — | **5,397** | **1,470** | **100%** |

| 类别与目标尺寸分布 | 整图标注可视化（框 + 实例分割掩膜） |
| :---: | :---: |
| ![EDA 分布图](docs/assets/eda_distribution.png) | ![整图标注样例](docs/assets/eda_annotations.png) |

---

## 二、路线 1：传统视觉颜色特征 + 机器学习（单果基线）

在 6,865 颗裁剪单果（Train 5,395 / Val 1,470）上提取 **68 维 Lab/HSV 颜色特征**（Lab CLAHE 光照归一化 + 中心椭圆 ROI 屏蔽枝叶 + 去高光滤波 + 红/橙/绿像素占比）：

| 模型 | Accuracy | Macro-F1 | `l_green` F1 | `l_half_ripened` F1 | `l_fully_ripened` F1 | 训练耗时 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **LogisticRegression（最佳）** | **95.03%** | **91.80%** | 98.13% | 85.31% | 91.97% | 0.23s |
| RandomForest | 94.76% | 91.34% | 98.07% | 84.38% | 91.58% | 0.69s |
| SVM (RBF) | 94.63% | 90.98% | 98.13% | 83.22% | 91.60% | 1.13s |

| 三模型混淆矩阵对比 | Top-15 特征重要性 |
| :---: | :---: |
| ![传统模型混淆矩阵](docs/assets/trad_confusion_matrix.png) | ![特征重要性](docs/assets/trad_feature_importance.png) |

---

## 三、路线 2：深度学习三模型对比与掩膜-颜色融合

针对成熟度任务限制色调增强 `hsv_h=0.005`（防止半熟果偏色失真），在本地 RTX 4060（8GB）上完成 3 组模型对比训练（60 epochs，`imgsz=640`）：

| 模型 | 任务类型 | 权重大小 | Precision | Recall | Box mAP@0.5 | Box mAP@0.5:0.95 | Mask mAP@0.5 / 0.5:0.95 | 单图推理 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Mask R-CNN R50-FPN（Laboro 官方基线） | 实例分割 | 重型 / 4×V100 | — | — | — | 62.70% | — / 63.10% | — |
| **YOLO11n** | 目标检测 | 5.5 MB | 80.29% | 77.71% | 83.11% | 67.32% | — | 5.8 ms |
| **YOLO11n-seg** | 实例分割 | 6.0 MB | 79.85% | 77.73% | 83.25% | 67.94% | **81.64% / 60.76%** | 6.4 ms |
| **YOLO11s（最佳精度）** | 目标检测 | 19.2 MB | **82.21%** | **80.07%** | **85.31%** | **71.51% (+8.81)** | — | **5.9 ms** |

### 掩膜引导果面红区量化融合（YOLO11n-seg + Lab/HSV 双校验）
利用 `YOLO11n-seg` 输出的精准果实掩膜去除枝叶背景后，仅在纯果面像素内计算 Lab `a*` 与红/橙像素占比，输出 **0–100% 连续成熟度评分**。在验证集 1,523 颗检出果实上，深度学习分类与传统物理颜色分级一致率达 **90.54%**，剩余 9.46% 边界样本自动标 `!` 提示复核。

![掩膜颜色量化融合可视化](docs/assets/seg_fusion_grid.png)

<details>
<summary>点击展开：YOLO11n 验证集整图检测 6 宫格与 YOLO11s 训练收敛曲线</summary>

![YOLO11n 预测 6 宫格](docs/assets/yolo11n_predictions_grid.png)
![YOLO11s 训练曲线](docs/assets/yolo11s_results.png)

</details>

---

## 四、消融实验与 A/B/C/D 困难场景鲁棒性压测

### 1. 传统 CV 特征模块消融（1,470 颗单果验证集）

| 实验配置 | 特征维度 | Accuracy | Macro-F1 | 相对完整版变化 |
| :--- | :---: | :---: | :---: | :---: |
| **Full（Lab CLAHE + 椭圆 ROI + 68d）** | 68 | **95.03%** | **91.80%** | Baseline |
| w/o Lab CLAHE 光照归一化 | 68 | 94.63% | 91.13% | -0.67% F1 |
| w/o 椭圆 ROI（全局矩形框） | 48 | 92.86% | 88.63% | -3.17% F1 |
| 仅 RGB/HSV（去除 Lab 色彩空间） | 30 | 92.38% | 87.67% | **-4.13% F1** |

### 2. 温室 A/B/C/D 困难场景压力测试（`YOLO11s` 在 73 张验证图上评测）

| 测试场景 | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | 退化评估 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Clean（标准温室光照）** | 82.21% | 80.07% | **85.31%** | **71.51%** | 基准 |
| **D：强阴影 / 不均光照** | 85.44% | 76.60% | **84.61%** | **70.83%** | 几乎无衰减（-0.70%） |
| **B：强反光 / 过曝高光** | 74.98% | 77.83% | 79.47% | 65.49% | 轻度衰减（-5.84%） |
| **C：镜头起雾 / 模糊** | 78.95% | 70.81% | 78.00% | 65.62% | 中度衰减（-7.31%） |
| **A：暗光 / 低照度** | 74.57% | 70.56% | 73.39% | 58.91% | 最敏感场景（-11.92%） |

| 消融与鲁棒性定量对比 | A/B/C/D 四场景实测可视化 |
| :---: | :---: |
| ![消融与鲁棒性柱状图](docs/assets/ablation_chart.png) | ![四场景鲁棒性可视化](docs/assets/robustness_grid.png) |

---

## 五、快速运行与交互式 Web Demo

```powershell
# 1. 激活虚拟环境
.\.venv\Scripts\Activate.ps1

# 2. 启动 Streamlit 小番茄成熟度智能鉴别 Web 系统
streamlit run src/app/streamlit_app.py

# 3. 数据处理与 EDA
python -m src.data.eda
python -m src.data.prepare_yolo --task det
python -m src.data.prepare_yolo --task seg --out-dir data/processed/yolo_cherry_seg
python -m src.data.crop_single_fruits

# 4. 传统基线 / YOLO11 训练 / 掩膜融合 / 消融压测
python -m src.traditional.train_baseline
python -m src.dl.train_yolo --model weights/yolo11s.pt --epochs 60 --batch 12 --name yolo11s_cherry
python -m src.dl.train_yolo --model weights/yolo11n-seg.pt --data configs/cherry_tomato_seg.yaml --epochs 60 --batch 12 --name yolo11n_seg_cherry
python -m src.dl.predict_seg_fusion --weights weights/yolo11n_seg_cherry_best.pt
python -m src.eval.ablation_and_robustness --weights weights/yolo11s_cherry_best.pt
```

---

## 六、目录结构

```text
tomato_ripeness_classification/
├── configs/                        # cherry_tomato.yaml & cherry_tomato_seg.yaml
├── data/                           # 原始 Laboro Tomato 与处理后的 YOLO / 单果数据（git 忽略）
├── docs/
│   └── assets/                     # README 与技术汇报精选图表
├── src/
│   ├── data/                       # common.py / eda.py / prepare_yolo.py / crop_single_fruits.py
│   ├── traditional/                # color_features.py / train_baseline.py
│   ├── dl/                         # train_yolo.py / predict_yolo.py / predict_seg_fusion.py
│   ├── eval/                       # ablation_and_robustness.py
│   └── app/                        # streamlit_app.py（交互式 Web 演示系统）
├── weights/                        # 训练权重（git 忽略）
├── outputs/                        # 完整实验输出（git 忽略）
├── requirements.txt
└── README.md
```
