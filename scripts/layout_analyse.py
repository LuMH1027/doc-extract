import sys
import os
# 获取当前文件的绝对路径，并将父目录添加到 sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)
import cv2
from layout_analysis.doclayout_yolo import YOLOv10


def convert_format(yolo_res, id_to_names, ):
    """
    convert yolo format to pdf-extract format.
    """
    res_list = []
    for xyxy, conf, cla in zip(yolo_res.boxes.xyxy.cpu(), yolo_res.boxes.conf.cpu(), yolo_res.boxes.cls.cpu()):
        xmin, ymin, xmax, ymax = [int(p.item()) for p in xyxy]
        new_item = {
            'category_type': id_to_names[int(cla.item())],
            'poly': [xmin, ymin, xmax, ymin, xmax, ymax, xmin, ymax],
            'score': round(float(conf.item()), 2),
        }
        res_list.append(new_item)
    return res_list


import json

# 将结果保存到 JSON 文件


def save_results_to_json(result, file_path):
    with open(file_path, 'w') as f:
        json.dump(result, f, indent=4)


# Load the pre-trained model
layout_model = YOLOv10(
    "models\DocLayout_YOLO_DocStructBench_imgsz1280_2501\doclayout_yolo_docstructbench_imgsz1280_2501.pt")
image = ""  # PIL Image
pdf_extract_res = []
mf_image_list = []
latex_filling_list = []

img_W, img_H = image.size
if layout_model is not None:
    ori_layout_res = layout_model.predict([image], "")[0]
    layout_res = convert_format(
        ori_layout_res, layout_model.names)
else:
    layout_res = []
page_res = {'layout_dets': layout_res}
page_res['page_info'] = dict(
    page_no=0,
    height=img_H,
    width=img_W
)
# 保存 layout 结果到指定的文件
output_file = "output/layout_result.json"
save_results_to_json(page_res, output_file)
