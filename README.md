# 文档提取与分析项目



本项目旨在通过深度学习技术实现文档的布局分析、公式检测与识别、OCR 等功能，基于 Ultralytics YOLO 框架进行开发。

## 外部库使用
1. 版面分析
  - doclayout_yolo
2. 公式检测
  - ultralytics
  - torch
3. 公式识别
  - unimernet
4. 光学字符识别
  - paddleocr
5. 图片读入
  - PIL
  - torchvision

## 项目结构

- **assets/**: 存放项目相关的资源文件，如图片和脚本。
- **models/**: 包含模型相关的配置和训练文件。
- **output/**: 存放模型运行后的输出结果。
- **scripts/**: 包含辅助运行的脚本文件。
- **src/**: 核心代码，包括配置、数据处理、模型训练与评估等。
- **utils/**: 工具函数和脚本。

## 快速开始

### 环境依赖

请确保已安装以下依赖：
- Python >= 3.8
- PyTorch >= 1.7
- 其他依赖请参考 [requirements.txt](requirements.txt)。

安装依赖：
```bash
pip install -r requirements.txt
```

文档解析为 JSON：
```python
python ./src/extract_doc.py
```
结果保存在 `output/page_res1.json` 中。

将 JSON 转化为 Markdown：
```python
python ./utils/json2md.py
```
结果保存在 `output/page_res1.md` 中。
## 项目流程具体介绍
以下是润色后的文档解析步骤说明，内容更加详细、清晰，适合用于项目文档或比赛材料：

---

## 文档解析流程

本项目通过以下步骤将文档解析为 Markdown 格式，结合了深度学习模型、OCR 技术和数据处理方法，确保了高效且准确的文档解析与转换：

### **1. 文档输入**
- **输入类型**：支持图片格式的文档，如 `.jpg`、`.png` 等图像格式。
- **入口函数**：`extract_single_image`（位于 `extract_doc.py`）。
- **主要任务**：
  - 加载输入文档（图片格式）。
  - 初始化所需的模型，包括布局分析模型、公式检测模型和 OCR 模型等。

```python
image = Image.open(image_path)  # 加载图像文件
```

---

### **2. 布局分析**
- **模块**：`layout_analyse`（位于 `doclayout_yolo`）。
- **功能**：
  - 使用 YOLOv10 模型对文档进行布局分析，自动识别文档中的不同区域（如标题、段落、图片、表格等）。
  - **核心代码**：
    ```python
    layout_model = YOLOv10("models/layout_analyse/doclayout_yolo_docstructbench_imgsz1280_2501.pt")
    ori_layout_res = layout_model.predict(image)[0]
    layout_res = convert_format(ori_layout_res, layout_model.names)
    ```
  - **输出**：
    - 生成包含文档区域类别（如标题、段落等）和区域坐标的结构化数据，供后续模块使用。

---

### **3. 数学公式检测与识别**
- **模块**：`formula_detection` 和 `formula_recognition`。
- **功能**：
  - **公式检测**：使用 `YOLOFD` 模型检测文档中的数学公式区域。
    - 通过卷积神经网络检测公式的边界框。
    ```python
    mfd_model = YOLOFD(mfd_config)
    mfd_res = mfd_model.predict([image], ".")[0]
    ```
  - **公式识别**：使用 `UniMERNetFR` 模型识别公式内容，将公式区域转化为 LaTeX 格式。
    ```python
    mfr_model = UniMERNetFR(mfr_config)
    output = mfr_model.model.generate({'image': imgs})
    ```
  - **输出**：
    - 生成公式的 LaTeX 表示，以便后续集成到文档中。

---

### **4. OCR（光学字符识别）**
- **模块**：`ocr`（如 `ModifiedPaddleOCR`）。
- **功能**：
  - 对文档中的文本区域进行 OCR 处理，提取文字内容。
  - **核心代码**：
    ```python
    ocr_res = ocr_model.ocr(new_image, mfd_res=adjusted_mfdetrec_res)[0]
    ```
  - **输出**：
    - 生成每个文本区域的文字内容及其置信度信息，用于后续的文档构建。

---

### **5. 数据整合**
- **功能**：
  - 将布局分析、公式检测与识别、OCR 的结果整合为统一的结构化数据。
  - **核心代码**：
    ```python
    page_res = {
        'layout_dets': layout_res,  # 布局分析结果
        'page_info': {'page_no': 0, 'height': img_H, 'width': img_W}  # 页面信息
    }
    ```
  - 结构化数据包含了文档的各个部分，便于转换为其他格式（如 JSON 或 Markdown）。

---

### **6. 转换为 JSON**
- **功能**：
  - 将整合后的结构化数据保存为 JSON 格式，便于存储、查看和后续处理。
  - **核心代码**：
    ```python
    save_results_to_json(page_res, "output/page_res.json")
    ```
  - **输出**：
    - 生成 `page_res.json` 文件，包含文档的详细结构化数据，便于进一步分析或转换。

---

### **7. 转换为 Markdown**
- **模块**：`utils/json2md.py`。
- **功能**：
  - 将 JSON 格式的数据解析并转换为 Markdown 格式，便于以更易读的方式展示文档内容。
  - **核心代码**：
    ```python
    python ./utils/json2md.py
    ```
  - **输出**：
    - 生成 `page_res1.md` 文件，包含文档的 Markdown 表示，适合在平台上展示或进一步编辑。

---

### **8. 输出结果**
- **最终结果**：
  - **JSON 文件**：`output/page_res.json`，包含文档的结构化数据。
  - **Markdown 文件**：`output/page_res1.md`，包含文档的 Markdown 表示，适合展示和后续编辑。

---

通过以上步骤，本项目成功实现了从输入文档到 Markdown 格式的完整转换流程。该流程结合了深度学习模型（如 YOLO 和 UniMERNet）和 OCR 技术，确保了文档解析的高效性和准确性，并为文档内容的展示提供了简洁的 Markdown 格式输出。


## 项目结构详细介绍

本项目的目录结构设计清晰，便于开发、维护和扩展。以下是各个目录的详细说明：

### **assets/**

该目录用于存放项目相关的资源文件，包括但不限于以下内容：
- 示例图片：用于模型测试或文档说明的示例图片。

### **models/**

该目录包含与模型相关的所有文件，包括：
- 模型配置文件：定义模型结构和参数的配置文件。
- 预训练模型：用于初始化模型训练的预训练权重文件。

### **output/**

该目录用于存放模型运行后的输出结果，包括：
- JSON 文件：文档解析后的结构化数据。
- Markdown 文件：将 JSON 数据转换为 Markdown 格式后的结果。
- 其他输出：如模型预测的可视化结果。

### **scripts/**

该目录包含辅助运行的脚本文件，例如：
- 数据预处理脚本：用于清洗和格式化输入数据。
- 自动化脚本：用于批量运行模型或生成报告的脚本。

### **src/**

核心代码目录，包含项目的主要功能模块：
- **配置模块**：管理项目的全局配置。
- **文档版面分析 (Layout Analysis, LA) 模块**：用于实现文档版面分析功能。通过分析文档的布局结构，识别和分类文档中的不同区域（如标题、段落、图片等），为后续的信息提取和内容处理奠定基础。
- **数学公式识别 (Mathematical Formula Recognition, MFR) 模块**：用于实现数学公式的识别与填充功能。该模块通过深度学习算法，自动识别文档中的数学公式，并结合上下文对公式内容进行填充，以确保文档的准确性和完整性。
- **数学公式检测 (Mathematical Formula Detection, MFD) 模块**：专注于文档中数学公式的检测和定位。通过高效的计算机视觉技术，精确检测文档中的公式区域，为后续处理和分析提供高质量的基础数据。
- **光学字符识别 (Optical Character Recognition, OCR) 模块**：负责文档图像中的文字识别。该模块使用先进的光学字符识别技术，将图像中的文字信息转化为可编辑的文本格式，支持多语言和复杂排版格式的精准识别。

### **utils/**

该目录包含项目中使用的工具函数和脚本，例如：
- 文件操作工具：如文件读取、写入和格式转换。
- 数据可视化工具：用于生成模型预测的可视化结果。
- 通用工具：如日志记录、时间管理等辅助功能。

### **requirements.txt**

该文件列出了项目运行所需的所有依赖库，便于快速搭建运行环境。

### **README.md**

项目的说明文档，提供了项目的概述、使用方法和目录结构说明。

### **其他文件**

- **配置文件**：如 `.yaml` 文件，用于定义数据集路径、模型参数等。
- **日志文件**：记录项目运行过程中的关键信息。

通过以上结构设计，项目的功能模块化清晰，便于开发者快速上手和扩展。
