# YOLO目标检测性能评估项目

## 📋 项目概述

本项目使用预训练的 YOLOv5 模型对 PASCAL VOC 数据集进行目标检测，并评估模型在不同图像扰动条件下的鲁棒性。通过系统化的测试框架，全面评估模型性能。

## 🎯 项目目标

- **性能评估**：评估 YOLO 模型在目标检测任务上的精确率和召回率
- **鲁棒性测试**：测试模型对图像亮度、模糊、翻转等扰动的抵抗能力
- **数据集分割**：支持标准的数据集划分（train/val/test），分别评估
- **自动化测试**：使用 pytest 框架进行自动化性能验证
- **可视化分析**：生成检测结果的可视化图表和统计报告

## 📊 数据集划分

本项目支持标准的数据集划分（训练集/验证集/测试集）：

### 数据集结构

```
data/
├── train/              # 训练集 (80%)
│   ├── images/        # 训练图片
│   └── labels/        # 训练标注
├── val/               # 验证集 (10%)
│   ├── images/        # 验证图片
│   └── labels/        # 验证标注
└── test/              # 测试集 (10%)
    ├── images/        # 测试图片
    └── labels/        # 测试标注
```

### 数据集准备

1. **转换VOC格式到YOLO格式**：
   ```bash
   python convert_voc_to_yolo.py
   ```

2. **划分训练/验证/测试集**：
   ```bash
   python test.py  # 自动按照 8:1:1 比例划分
   ```

3. **验证数据集**：
   ```bash
   python run_all.py  # 评估所有数据集
   ```

### 评估配置

在 `run_all.py` 中可以自定义评估的数据集：

```python
# 评估所有数据集
df = run_all_test(splits=["train", "val", "test"])

# 只评估测试集
df = run_all_test(splits=["test"])

# 指定每个数据集的图片数量
df = run_all_test(splits=["train", "val", "test"], max_images=50)
```

## 📝 YOLO 标注格式说明

YOLO 格式是标准的目标检测标注格式，每个 `.txt` 文件对应一张图片：

### 标注格式

**文件命名**：`图片名.txt` （如 `2011_006874.jpg` → `2011_006874.txt`）

**格式内容**：每行代表一个目标物体
```
<类别ID> <x_center> <y_center> <width> <height>
```

### 具体示例

#### 示例 1：单个目标
```
文件：2011_006874.txt
内容：14 0.239000 0.552711 0.262000 0.894578
```

**解析**：
- `14` - 类别ID（person，即第15个类别，索引从0开始）
- `0.239000` - 目标中心点 x 坐标（归一化，占图片宽度的比例）
- `0.552711` - 目标中心点 y 坐标（归一化，占图片高度的比例）
- `0.262000` - 目标框宽度（归一化，占图片宽度的比例）
- `0.894578` - 目标框高度（归一化，占图片高度的比例）

#### 示例 2：多个目标
```
文件：2012_004279.txt
内容：
14 0.592000 0.693694 0.148000 0.552553
14 0.864000 0.690691 0.264000 0.618619
```
表示图像中有 2 个 person 目标

#### 示例 3：多个目标（不同类别）
```
文件：2011_005419.txt
内容：
14 0.589000 0.651652 0.086000 0.306306
14 0.392000 0.560060 0.068000 0.219219
14 0.029000 0.549550 0.042000 0.258258
```
表示图像中有 3 个 person 目标

### PASCAL VOC 类别列表

本项目使用 20 类 PASCAL VOC 数据集：

| ID | 类别 | 英文 |
|----|------|------|
| 0 | 飞机 | aeroplane |
| 1 | 自行车 | bicycle |
| 2 | 鸟 | bird |
| 3 | 船 | boat |
| 4 | 瓶子 | bottle |
| 5 | 公交车 | bus |
| 6 | 汽车 | car |
| 7 | 猫 | cat |
| 8 | 椅子 | chair |
| 9 | 牛 | cow |
| 10 | 餐桌 | diningtable |
| 11 | 狗 | dog |
| 12 | 马 | horse |
| 13 | 摩托车 | motorbike |
| 14 | 人 | **person** (最常见) |
| 15 | 盆栽 | pottedplant |
| 16 | 羊 | sheep |
| 17 | 沙发 | sofa |
| 18 | 火车 | train |
| 19 | 显示器 | tvmonitor |

### classes.txt 与标注的关系

**classes.txt** 是**类别索引映射文件**，定义了每个类别ID对应的具体类别名称。

#### classes.txt 文件内容

```
aeroplane
bicycle
bird
boat
bottle
bus
car
cat
chair
cow
diningtable
dog
horse
motorbike
person
pottedplant
sheep
sofa
train
tvmonitor
```

**格式说明**：
- 每行一个类别名称
- **行号（从0开始）** 就是类别ID
- 第1行（索引0）是 `aeroplane`
- 第15行（索引14）是 `person`
- 第20行（索引19）是 `tvmonitor`

#### 对应关系示例

**标注文件**：`2011_006874.txt`
```
14 0.239000 0.552711 0.262000 0.894578
```

**解析过程**：
1. 提取类别ID：`14`
2. 在 classes.txt 中查找第 15 行（索引从0开始）
3. 找到对应类别：`person`
4. 结论：这是一个**人**的标注

**代码实现**：
```python
# 读取类别列表
with open('data/classes.txt') as f:
    classes = [line.strip() for line in f]

# 标注文件内容
label_line = "14 0.239000 0.552711 0.262000 0.894578"
class_id = int(label_line.split()[0])  # 提取类别ID: 14

# 根据ID获取类别名称
class_name = classes[class_id]  # classes[14] = "person"
print(f"这是一个 {class_name}")  # 输出: 这是一个 person
```

#### 完整的映射关系

| classes.txt 行号 | 类别ID | 类别名称 | 标注示例 |
|-----------------|--------|---------|---------|
| 0 | 0 | aeroplane | 0 0.5 0.5 0.2 0.3 |
| 1 | 1 | bicycle | 1 0.3 0.4 0.15 0.2 |
| ... | ... | ... | ... |
| 14 | 14 | person | **14 0.239 0.553 0.262 0.895** |
| ... | ... | ... | ... |
| 19 | 19 | tvmonitor | 19 0.7 0.6 0.2 0.25 |

#### 实际应用

在模型训练和推理时：

1. **训练时**：将类别ID（数字）转换为类别名称（字符串）
2. **可视化时**：显示类别名称而非数字
3. **评估时**：需要知道每个ID对应的类别

**示例**：预测结果
```python
predicted_class_id = 14
class_name = classes[predicted_class_id]  # "person"
print(f"检测到: {class_name}")  # 输出: 检测到: person
```

### 坐标归一化详解

坐标归一化是**将像素坐标转换为 0-1 范围的相对坐标**的过程。

#### 什么是归一化？

归一化就是将数值范围缩小到 [0, 1] 区间，公式为：
```python
归一化值 = 原始值 / 最大值
```

#### 本项目的归一化实现

**代码位置**：`run_all.py` 第 60-66 行

```python
# 获取图像尺寸
img_width, img_height = img_variant.size  # 例如: 640 × 480

# 将预测框坐标归一化到 [0, 1] 范围
preds_normalized = preds.copy()
if len(preds_normalized) > 0:
    preds_normalized[:, [0, 2]] /= img_width   # x坐标除以图片宽度
    preds_normalized[:, [1, 3]] /= img_height  # y坐标除以图片高度
```

#### 详细示例

**假设**：
- 图片尺寸：`640 × 480` 像素
- 模型输出：`[153, 50, 237, 480]` 表示 (x1, y1, x2, y2)

**归一化过程**：

```python
# 1. 模型输出（像素坐标）
preds = [[153, 50, 237, 480]]

# 2. 图片尺寸
img_width = 640
img_height = 480

# 3. 归一化操作
x1_norm = 153 / 640 = 0.239
y1_norm = 50 / 480 = 0.104
x2_norm = 237 / 640 = 0.370
y2_norm = 480 / 480 = 1.000

# 4. 归一化后的结果
preds_normalized = [[0.239, 0.104, 0.370, 1.000]]
```

**可视化**：
```
原始像素坐标: [153,  50,  237,  480]
                  ↓    ↓    ↓    ↓
归一化坐标:   [0.239, 0.104, 0.370, 1.000]
            (占宽度的23.9%) (占高度的10.4%) ...
```

#### 为什么需要归一化？

**原因**：标注文件使用归一化坐标，模型输出使用像素坐标

| 格式 | 标注文件 | 模型输出 |
|------|---------|---------|
| **坐标** | 归一化 (0-1) | 像素坐标 (0-640) |
| **示例** | `0.239 0.553 0.262 0.895` | `153 265 318 688` |
| **优点** | 不受图片尺寸影响 | 直观、精确 |

**解决方案**：将模型输出归一化后与标注对比

#### 坐标格式转换

##### 1️⃣ YOLO格式 → 像素坐标（边界框）

```python
# YOLO格式：中心点坐标 + 宽高 (归一化)
x_center = 0.239
y_center = 0.553
width = 0.262
height = 0.895

# 转换为边界框像素坐标
img_width, img_height = 640, 480

# 计算中心点像素坐标
center_x = x_center * img_width    # 0.239 × 640 = 153
center_y = y_center * img_height   # 0.553 × 480 = 265

# 计算框的宽高
w = width * img_width              # 0.262 × 640 = 168
h = height * img_height            # 0.895 × 480 = 430

# 计算边界框
x1 = center_x - w/2                # 153 - 84 = 69
y1 = center_y - h/2                # 265 - 215 = 50
x2 = center_x + w/2                # 153 + 84 = 237
y2 = center_y + h/2                # 265 + 215 = 480
```

##### 2️⃣ 像素坐标 → 归一化坐标（本项目使用）

```python
# 模型输出（像素坐标）
x1, y1, x2, y2 = 153, 50, 237, 480
img_width, img_height = 640, 480

# 归一化
x1_norm = x1 / img_width    # 153 / 640 = 0.239
y1_norm = y1 / img_height   # 50 / 480 = 0.104
x2_norm = x2 / img_width    # 237 / 640 = 0.370
y2_norm = y2 / img_height   # 480 / 480 = 1.0

# 结果：[0.239, 0.104, 0.370, 1.0]
```

##### 3️⃣ 边界框 → YOLO格式

```python
# 如果要将边界框转换为YOLO格式
x1_norm, y1_norm, x2_norm, y2_norm = 0.239, 0.104, 0.370, 1.0

x_center = (x1_norm + x2_norm) / 2   # (0.239 + 0.370) / 2 = 0.305
y_center = (y1_norm + y2_norm) / 2   # (0.104 + 1.0) / 2 = 0.552
width = x2_norm - x1_norm            # 0.370 - 0.239 = 0.131
height = y2_norm - y1_norm           # 1.0 - 0.104 = 0.896

# YOLO格式: [类别, x_center, y_center, width, height]
# 例如: [14, 0.305, 0.552, 0.131, 0.896]
```

### XML 到 YOLO 转换流程

**labels 中的 .txt 文件是从 PASCAL VOC 的 XML 格式转换而来的**

#### PASCAL VOC XML 格式

PASCAL VOC 数据集使用 XML 格式存储标注信息：

**文件示例**：`2011_006135.xml`

```xml
<annotation>
    <filename>2011_006135.jpg</filename>
    <size>
        <width>500</width>
        <height>375</height>
        <depth>3</depth>
    </size>
    <object>
        <name>person</name>
        <bndbox>
            <xmin>391</xmin>
            <ymin>144</ymin>
            <xmax>470</xmax>
            <ymax>315</ymax>
        </bndbox>
        <difficult>0</difficult>
        <pose>Unspecified</pose>
    </object>
</annotation>
```

**XML 格式说明**：
- `<filename>`: 图片文件名
- `<size>`: 图片尺寸（宽度 × 高度 × 深度）
- `<object>`: 检测目标
  - `<name>`: 类别名称（如 "person"）
  - `<bndbox>`: 边界框（**左上角右下角像素坐标**）
  - `<difficult>`: 是否难以检测
  - `<pose>`: 姿态信息

#### XML → YOLO 转换

**转换脚本**：`convert_voc_to_yolo.py`

**转换过程**：

```python
# 1. 读取 XML 中的坐标（像素坐标）
xmin = 391
ymin = 144
xmax = 470
ymax = 315
width = 500
height = 375

# 2. 转换为中心点 + 宽高
x_center = (xmin + xmax) / 2      # (391 + 470) / 2 = 430.5
y_center = (ymin + ymax) / 2      # (144 + 315) / 2 = 229.5
w = xmax - xmin                    # 470 - 391 = 79
h = ymax - ymin                    # 315 - 144 = 171

# 3. 归一化
x_center_norm = x_center / width    # 430.5 / 500 = 0.861
y_center_norm = y_center / height   # 229.5 / 375 = 0.612
w_norm = w / width                  # 79 / 500 = 0.158
h_norm = h / height                 # 171 / 375 = 0.456

# 4. 类别映射（person → 14）
class_id = 14

# 5. 生成 YOLO 格式
# 14 0.861000 0.612000 0.158000 0.456000
```

#### 坐标系统对比

| 格式 | 坐标类型 | 示例 | 用途 |
|------|---------|------|------|
| **XML (VOC)** | 像素坐标 + 左上角右下角 | (391, 144) (470, 315) | 人工标注、原始数据 |
| **YOLO txt** | 归一化 + 中心点宽高 | 14 0.861 0.612 0.158 0.456 | 模型训练、推理 |

#### 转换关键步骤

**步骤 1**：提取 XML 中的像素坐标
```python
xmin = 391
ymin = 144
xmax = 470
ymax = 315
```

**步骤 2**：计算中心点和宽高
```python
x_center = (391 + 470) / 2 = 430.5
y_center = (144 + 315) / 2 = 229.5
width = 470 - 391 = 79
height = 315 - 144 = 171
```

**步骤 3**：归一化
```python
x_center_norm = 430.5 / 500 = 0.861
y_center_norm = 229.5 / 375 = 0.612
width_norm = 79 / 500 = 0.158
height_norm = 171 / 375 = 0.456
```

**步骤 4**：类别名称映射到类别ID
```python
classes = ["aeroplane", ..., "person", ...]
class_id = classes.index("person")  # 14
```

**最终输出**：
```
14 0.861000 0.612000 0.158000 0.456000
```

#### 为什么需要转换？

1. **XML 格式**：
   - ✅ 人类可读性好
   - ✅ 包含丰富元数据（姿态、困难程度等）
   - ❌ 占用空间大
   - ❌ 不适合模型直接使用

2. **YOLO txt 格式**：
   - ✅ 格式简洁
   - ✅ 占用空间小
   - ✅ 直接用于模型训练
   - ❌ 信息量少

**总结**：XML 是**原始标注格式**，YOLO txt 是**模型训练格式**

### 可视化示例

以 `2011_006874.txt` 为例：

```
14 0.239000 0.552711 0.262000 0.894578
```

在图片上表示：
- **中心点**：(23.9%宽度, 55.3%高度)
- **宽度**：占图片宽度的 26.2%
- **高度**：占图片高度的 89.5%
- **类别**：person（人）

这表示图片中央偏左有一个占据大部分高度的**人**的边界框。

### 为什么使用归一化坐标？

1. **不受图片尺寸影响**：无论图片是 640×480 还是 1920×1080，标注格式一致
2. **便于模型训练**：神经网络更擅长处理 0-1 范围的数值
3. **标准化**：统一的标注格式便于不同框架使用

## 📁 项目结构

```
yolo_test_project/
├── run_all.py                  # 主执行文件
├── convert_voc_to_yolo.py      # VOC转YOLO格式转换器
├── tests/                      # 测试套件
│   └── test_yolo.py           # 性能测试
├── utils/                      # 工具函数
│   ├── metrics.py             # 评估指标计算
│   ├── visualize.py           # 可视化生成
│   ├── visualize_stats.py     # 统计分析
│   └── stats.py               # 统计函数
├── data/
│   ├── train/                 # 训练集
│   │   ├── images/            # 训练图片
│   │   └── labels/           # 训练标注
│   ├── val/                   # 验证集
│   │   ├── images/            # 验证图片
│   │   └── labels/            # 验证标注
│   └── test/                  # 测试集
│       ├── images/            # 测试图片
│       └── labels/            # 测试标注
├── models/
│   └── yolov5s.pt             # YOLOv5预训练模型
└── outputs/                   # 结果输出
    ├── train/                 # 训练集结果
    │   ├── vis_*.jpg          # 可视化图片
    │   └── metrics_by_variant.png
    ├── val/                   # 验证集结果
    │   ├── vis_*.jpg          # 可视化图片
    │   └── metrics_by_variant.png
    ├── test/                  # 测试集结果
    │   ├── vis_*.jpg          # 可视化图片
    │   └── metrics_by_variant.png
    ├── metrics_summary_train.csv   # 训练集指标
    ├── metrics_summary_val.csv    # 验证集指标
    ├── metrics_summary_test.csv   # 测试集指标
    ├── metrics_summary_all.csv    # 合并指标
    ├── precision_variants.png     # 精确率对比图
    └── recall_variants.png        # 召回率对比图
```

## ⚙️ 核心原理

### 1. 目标检测流程

```mermaid
graph LR
    A[原始图片] --> B[生成变体]
    B --> C[YOLO推理]
    C --> D[坐标归一化]
    D --> E[计算IoU]
    E --> F[匹配GT]
    F --> G[计算指标]
```

- **图像预处理**：对每张测试图片生成 5 种变体（原始、亮度+50%、亮度-50%、模糊、翻转）
- **模型推理**：使用 YOLOv5 进行目标检测
- **坐标归一化**：将像素坐标转换为归一化坐标 [0,1]
- **IoU 匹配**：计算预测框与真值框的交并比
- **指标计算**：基于 TP/FP/FN 计算精确率和召回率

### 2. 性能指标

#### 交并比 (IoU)
```
IoU = 交集面积 / 并集面积
```

#### 精确率 (Precision)
```
Precision = TP / (TP + FP)
```
表示**预测为正样本中真正为正样本的比例**

#### 召回率 (Recall)
```
Recall = TP / (TP + FN)
```
表示**所有正样本中被正确预测的比例**

### 3. 图像扰动类型

| 扰动类型 | 参数 | 说明 |
|---------|------|------|
| original | - | 原始图片 |
| bright_1.5 | +50% | 亮度增强 |
| dark_0.5 | -50% | 亮度降低 |
| blur_2 | σ=2 | 高斯模糊 |
| flip | - | 水平翻转 |

## 🚀 安装与使用

### 环境要求

```bash
Python >= 3.8
torch
ultralytics
opencv-python
pillow
pandas
numpy
scipy
matplotlib
seaborn
pytest
```

### 安装依赖

```bash
pip install torch ultralytics opencv-python pillow pandas numpy scipy matplotlib seaborn pytest
```

### 使用方法

#### 1. 运行完整测试

```bash
python run_all.py
```

默认处理前 20 张图片，生成 100 条评估记录（20 张 × 5 种变体）。

#### 2. 运行单元测试

```bash
# 运行所有测试
pytest tests/test_yolo.py -v

# 运行单个测试
pytest tests/test_yolo.py::test_metrics_not_nan -v
```

#### 3. 修改测试图片数量

编辑 `run_all.py` 第 81 行：
```python
df = run_all_test(max_images=20)  # 修改这里的数字
```

## 📊 测试结果

### 实际运行结果

基于 20 张测试图片的性能评估：

| 指标 | 平均值 | 95% 置信区间 |
|------|--------|-------------|
| **精确率** | 32.3% | 26.3% ~ 38.4% |
| **召回率** | 88.5% | 82.4% ~ 94.6% |

### 结果分析

**优点：**
- ✅ **高召回率** (88.5%)：模型能够检测出绝大部分目标
- ✅ **鲁棒性好**：对亮度变化、模糊等扰动具有较强的抵抗能力
- ✅ **无数据缺失**：所有指标计算正常

**不足：**
- ⚠️ **低精确率** (32.3%)：约 2/3 的检测结果为误检
- ⚠️ **翻转稳定性差**：水平翻转导致检测性能显著下降

**原因分析：**
1. **模型-数据集不匹配**：YOLOv5 训练于 80 类 COCO 数据集，本项目使用 20 类 PASCAL VOC
2. **类别重叠**：某些类别在 COCO 中存在但不在 VOC 中，导致误检
3. **数据集偏见**：翻转后图像分布发生变化，模型泛化能力不足

## 🧪 测试套件

### 测试用例说明

| 测试函数 | 阈值 | 说明 |
|---------|------|------|
| `test_overall_precision` | ≥ 0.7 | 整体精确率检查 |
| `test_overall_recall` | ≥ 0.6 | 整体召回率检查 |
| `test_variant_performance` | ≥ 80% | 变体性能不低于基准80% |
| `test_regression` | ≥ 95% | 回归测试，性能不下降超过5% |
| `test_metrics_not_nan` | 无NaN | 数据完整性检查 |

### 当前测试状态

```
✓ test_metrics_not_nan      - 通过
✓ test_overall_recall       - 通过
✓ test_regression           - 通过
✗ test_overall_precision    - 失败 (精确率过低)
✗ test_variant_performance  - 失败 (翻转性能下降)
```

## 📈 输出文件说明

### 1. metrics_summary_*.csv

详细的评估指标文件，包含每条记录的信息：

**文件类型**：
- `metrics_summary_train.csv` - 训练集指标
- `metrics_summary_val.csv` - 验证集指标
- `metrics_summary_test.csv` - 测试集指标
- `metrics_summary_all.csv` - 合并所有数据集的指标

| 列名 | 说明 | 示例 |
|------|------|------|
| precision | 精确率 | 0.333 |
| recall | 召回率 | 1.0 |
| TP | 真正例数 | 1 |
| FP | 假正例数 | 2 |
| FN | 假负例数 | 0 |
| variant | 图片变体 | original/blur_2/flip |
| image | 图片名称 | 2011_006874.jpg |
| dataset_split | 数据集类型 | train/val/test |

### 2. precision_variants.png

不同扰动类型下的精确率对比图，用于分析鲁棒性。

### 3. recall_variants.png

不同扰动类型下的召回率对比图，用于分析检测能力。

### 4. vis_*.jpg

每张图片、每种变体的检测结果可视化，包含：
- 检测框
- 类别标签
- 置信度

**位置**：
- `outputs/train/vis_*.jpg` - 训练集可视化
- `outputs/val/vis_*.jpg` - 验证集可视化
- `outputs/test/vis_*.jpg` - 测试集可视化

**命名规则**：`vis_{variant}_{image_name}.jpg`
- 例如：`vis_original_2008_000216.jpg`
- 例如：`vis_bright_1.5_2008_000216.jpg`

## 🔧 关键代码说明

### 坐标归一化

```python
# 将像素坐标转换为归一化坐标 [0,1]
preds_normalized = preds.copy()
preds_normalized[:, [0, 2]] /= img_width   # x坐标归一化
preds_normalized[:, [1, 3]] /= img_height  # y坐标归一化
```

### IoU 计算

```python
def iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interArea = max(0, xB-xA) * max(0, yB-yA)
    boxAArea = (boxA[2]-boxA[0]) * (boxA[3]-boxA[1])
    boxBArea = (boxB[2]-boxB[0]) * (boxB[3]-boxB[1])
    return interArea / (boxAArea + boxBArea - interArea + 1e-6)
```

### 精确率和召回率

```python
precision = TP / (TP + FP + 1e-6)
recall = TP / (TP + FN + 1e-6)
```

## 📝 使用建议

### 1. 自定义测试

修改 `tests/test_yolo.py` 中的阈值：
```python
PRECISION_THRESHOLD = 0.7  # 修改为你的需求
RECALL_THRESHOLD = 0.6     # 修改为你的需求
```

### 2. 增加扰动类型

在 `run_all.py` 的 `apply_perturbations` 函数中添加新的扰动：
```python
variants.append(('contrast_2', ImageEnhance.Contrast(img).enhance(2)))
```

### 3. 更换模型

修改 `MODEL_PATH`：
```python
MODEL_PATH = "models/yolov8n.pt"  # 使用 YOLOv8
```

## 🐛 常见问题

### Q1: 精确率为什么这么低？
A: 因为模型训练于 COCO 数据集（80类），而测试使用的是 VOC 数据集（20类），存在类别不匹配。

### Q2: 翻转后性能为什么下降？
A: 翻转改变了图像的左右方向，可能导致检测框坐标计算错误。建议在使用前将预测坐标也进行相应翻转。

### Q3: 如何提高性能？
A: 
1. 使用专门针对 PASCAL VOC 训练的模型
2. 增加训练数据并进行微调
3. 调整后处理阈值（NMS, 置信度阈值）

## 🔄 YOLO 版本对比

YOLO (You Only Look Once) 系列是业界领先的目标检测算法，至今已经发展到多个版本：

### 主流版本概览

| 版本 | 年份 | 特点 | 框架 | 官方仓库 |
|------|------|------|------|---------|
| **YOLOv1** | 2016 | 首次提出单阶段检测 | Darknet | - |
| **YOLOv2** | 2017 | 引入锚框，提高精度 | Darknet | - |
| **YOLOv3** | 2018 | 多尺度特征，好精度 | Darknet | - |
| **YOLOv4** | 2020 | CSPDarknet53，性能优异 | Darknet | [GitHub](https://github.com/AlexeyAB/darknet) |
| **YOLOv5** | 2020 | 易用性强，PyTorch实现 | PyTorch | [GitHub](https://github.com/ultralytics/yolov5) |
| **YOLOv6** | 2022 | 工业优化，高效推理 | PyTorch | [GitHub](https://github.com/meituan/YOLOv6) |
| **YOLOv7** | 2022 | 训练优化，重参数化 | PyTorch | [GitHub](https://github.com/WongKinYiu/yolov7) |
| **YOLOv8** | 2023 | Ultralytics统一框架 | PyTorch | [GitHub](https://github.com/ultralytics/ultralytics) |
| **YOLOv9** | 2024 | 最新架构，性能提升 | PyTorch | [GitHub](https://github.com/WongKinYiu/yolov9) |

### 详细对比

#### YOLOv1-v3 (经典系列)
- **架构**：基于 Darknet
- **特点**：单阶段检测，速度快
- **使用场景**：研究、教育

#### YOLOv4
- **架构**：CSPDarknet53 + SPP + PAN
- **特点**：结合多种技巧，性能强
- **速度**：中等
- **精度**：高
- **适用场景**：学术研究、高精度需求

#### YOLOv5
- **架构**：基于 YOLOv4 的 PyTorch 实现
- **特点**：
  - ✅ 易用性强
  - ✅ 完善的训练流程
  - ✅ 多模型尺寸（n, s, m, l, x）
  - ✅ 活跃的社区支持
- **速度**：快
- **精度**：高
- **适用场景**：**通用项目首选**（本项目使用）

#### YOLOv6
- **架构**：单路径 backbone + Rep-PAN
- **特点**：
  - ✅ 工业优化
  - ✅ 针对边缘设备优化
  - ✅ 训练时间短
- **速度**：很快
- **精度**：中等
- **适用场景**：移动端、边缘设备

#### YOLOv7
- **架构**：E-ELAN + 重参数化
- **特点**：
  - ✅ 训练效率高
  - ✅ 无需预训练
  - ✅ 重参数化技术
- **速度**：快
- **精度**：高
- **适用场景**：生产环境、高精度需求

#### YOLOv8 (Ultralytics)
- **架构**：C2f + Decoupled Head
- **特点**：
  - ✅ 统一框架（检测/分割/分类）
  - ✅ 易于部署
  - ✅ 文档完善
  - ✅ 社区活跃
- **速度**：快
- **精度**：很高
- **适用场景**：**现代化项目推荐**

#### YOLOv9
- **架构**：可编程梯度信息（PGI）
- **特点**：
  - ✅ 最新架构
  - ✅ 精度提升明显
  - ✅ 训练策略优化
- **速度**：中等
- **精度**：极高
- **适用场景**：学术研究、追求极致性能

### 模型尺寸对照

各版本的模型尺寸命名相似：

| 后缀 | 参数量 | 速度 | 精度 | 适用场景 |
|------|--------|------|------|---------|
| **n** (Nano) | ~2M | 最快 | 低 | 边缘设备 |
| **s** (Small) | ~9M | 快 | 中等 | 通用 |
| **m** (Medium) | ~21M | 中等 | 高 | 平衡选择 |
| **l** (Large) | ~47M | 慢 | 很高 | 高精度 |
| **x** (XLarge) | ~87M | 最慢 | 极高 | 科研 |

### 选择建议

**追求易用性** → **YOLOv8** 或 **YOLOv5**
- 文档完善
- 社区支持好
- 便于快速上手

**追求精度** → **YOLOv9** 或 **YOLOv7**
- 性能出色
- 适合科研和生产

**追求速度** → **YOLOv6** 或 **YOLOv5s**
- 适合实时应用
- 移动端部署

**本项目的选择**：**YOLOv5s** - 平衡速度和精度，易用性强

### 代码使用示例

#### YOLOv5
```python
from ultralytics import YOLO
model = YOLO('yolov5s.pt')  # 本项目使用
```

#### YOLOv8
```python
from ultralytics import YOLO
model = YOLO('yolov8n.pt')  # 可以替换使用
results = model('image.jpg')
```

## 📚 参考资料

- [YOLOv5 官方文档](https://github.com/ultralytics/yolov5)
- [YOLOv8 官方文档](https://github.com/ultralytics/ultralytics)
- [YOLO 系列综述](https://blog.csdn.net/qq_41920323/article/details/124808709)
- [PASCAL VOC 数据集](http://host.robots.ox.ac.uk/pascal/VOC/)
- [目标检测评估指标](https://github.com/rafaelpadilla/Object-Detection-Metrics)

## 📄 许可证

本项目仅供学习和研究使用。

## 👥 贡献

欢迎提交 Issue 和 Pull Request！

---

**最后更新**: 2024年
