
import cv2
from layout_analyse.doclayout_yolo import YOLOv10
from PIL import Image
import os
from MathDataset import MathDataset
import re
import gc
from torchvision import transforms
import time
import torch
from PIL import Image, ImageDraw
from torchvision import transforms
from torch.utils.data import DataLoader
from formula_detection import YOLOFD
from formula_recognition import UniMERNetFR
from ocr import ModifiedPaddleOCR
from config import *
# from rapidocr import RapidOCR

# ocr_model = RapidOCR()


def latex_rm_whitespace(s: str):
    """Remove unnecessary whitespace from LaTeX code.
    """
    text_reg = r'(\\(operatorname|mathrm|text|mathbf)\s?\*? {.*?})'
    letter = '[a-zA-Z]'
    noletter = '[\W_^\d]'
    names = [x[0].replace(' ', '') for x in re.findall(text_reg, s)]
    s = re.sub(text_reg, lambda match: str(names.pop(0)), s)
    news = s
    while True:
        s = news
        news = re.sub(r'(?!\\ )(%s)\s+?(%s)' %
                      (noletter, noletter), r'\1\2', s)
        news = re.sub(r'(?!\\ )(%s)\s+?(%s)' %
                      (noletter, letter), r'\1\2', news)
        news = re.sub(r'(%s)\s+?(%s)' % (letter, noletter), r'\1\2', news)
        if news == s:
            break
    return s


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


def crop_img(input_res, input_pil_img, padding_x=0, padding_y=0):
    crop_xmin, crop_ymin = int(input_res['poly'][0]), int(input_res['poly'][1])
    crop_xmax, crop_ymax = int(input_res['poly'][4]), int(input_res['poly'][5])
    # Create a white background with an additional width and height of 50
    crop_new_width = crop_xmax - crop_xmin + padding_x * 2
    crop_new_height = crop_ymax - crop_ymin + padding_y * 2
    return_image = Image.new('RGB', (crop_new_width, crop_new_height), 'white')

    # Crop image
    crop_box = (crop_xmin, crop_ymin, crop_xmax, crop_ymax)
    cropped_img = input_pil_img.crop(crop_box)
    return_image.paste(cropped_img, (padding_x, padding_y))
    return_list = [padding_x, padding_y, crop_xmin, crop_ymin,
                   crop_xmax, crop_ymax, crop_new_width, crop_new_height]
    return return_image, return_list


import json

mfd_model = YOLOFD(
    mfd_config)

mfr_model = UniMERNetFR(
    mfr_config)

ocr_model = ModifiedPaddleOCR(
    ocr_config)

# 将结果保存到 JSON 文件


def save_results_to_json(result, file_path):
    with open(file_path, 'w') as f:
        json.dump(result, f, indent=4)


def extract_single_image(image=r"E:\contest\2025计算机应用能力大赛\2024上海大赛文档模板\2024上海大赛文档模板\doc_extract\assets\example\academic.jpg"):
    # Load the pre-trained model
    layout_model = YOLOv10(
        "models\layout_analyse\doclayout_yolo_docstructbench_imgsz1280_2501.pt")
    print(layout_model.names)
    pdf_extract_res = []
    mf_image_list = []
    latex_filling_list = []
    image_read = Image.open(image)
    img_W, img_H = image_read.size
    if layout_model is not None:
        ori_layout_res = layout_model.predict(image)[0]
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
    if mfd_model is not None:
        mfd_res = mfd_model.predict([image], ".")[0]
        for xyxy, conf, cla in zip(mfd_res.boxes.xyxy.cpu(), mfd_res.boxes.conf.cpu(), mfd_res.boxes.cls.cpu()):
            xmin, ymin, xmax, ymax = [int(p.item()) for p in xyxy]
            new_item = {
                'category_type': mfd_model.id_to_names[int(cla.item())],
                'poly': [xmin, ymin, xmax, ymin, xmax, ymax, xmin, ymax],
                'score': round(float(conf.item()), 2),
                'latex': '',
            }
            page_res['layout_dets'].append(new_item)
            if mfr_model is not None:
                latex_filling_list.append(new_item)
                bbox_img = image_read.crop((xmin, ymin, xmax, ymax))
                mf_image_list.append(bbox_img)

        pdf_extract_res.append(page_res)

        del mfd_res
        torch.cuda.empty_cache()
        gc.collect()
    # 保存 layout 结果到指定的文件
    # output_file = "output/page_res.json"
    # save_results_to_json(page_res, output_file)
    # Formula recognition, collect all formula images in whole pdf file, then batch infer them.
    if mfr_model is not None:
        a = time.time()
        dataset = MathDataset(mf_image_list, transform=transforms.Compose(
            [mfr_model.vis_processor, ]))
        dataloader = DataLoader(
            dataset, batch_size=mfr_model.batch_size, num_workers=0)

        mfr_res = []
        for imgs in dataloader:
            imgs = imgs.to(mfr_model.device)
            output = mfr_model.model.generate({'image': imgs})
            mfr_res.extend(output['pred_str'])
        for res, latex in zip(latex_filling_list, mfr_res):
            res['latex'] = latex_rm_whitespace(latex)
        b = time.time()
        print("formula nums:", len(mf_image_list),
              "mfr time:", round(b - a, 2))
    # ocr and table recognition
    layout_res = pdf_extract_res[0]['layout_dets']
    pil_img = image_read.copy()

    ocr_res_list = []
    table_res_list = []
    single_page_mfdetrec_res = []

    for res in layout_res:
        if res['category_type'] in mfd_model.id_to_names.values():
            single_page_mfdetrec_res.append({
                "bbox": [int(res['poly'][0]), int(res['poly'][1]),
                         int(res['poly'][4]), int(res['poly'][5])],
            })
        elif res['category_type'] in [layout_model.names[cid] for cid in [0, 1, 2, 4, 6, 7]]:
            ocr_res_list.append(res)
        elif res['category_type'] in [layout_model.names[5]]:
            table_res_list.append(res)

    ocr_start = time.time()
    # Process each area that requires OCR processing
    for res in ocr_res_list:
        new_image, useful_list = crop_img(
            res, pil_img, padding_x=25, padding_y=25)
        paste_x, paste_y, xmin, ymin, xmax, ymax, new_width, new_height = useful_list
        # Adjust the coordinates of the formula area
        adjusted_mfdetrec_res = []
        for mf_res in single_page_mfdetrec_res:
            mf_xmin, mf_ymin, mf_xmax, mf_ymax = mf_res["bbox"]
            # Adjust the coordinates of the formula area to the coordinates relative to the cropping area
            x0 = mf_xmin - xmin + paste_x
            y0 = mf_ymin - ymin + paste_y
            x1 = mf_xmax - xmin + paste_x
            y1 = mf_ymax - ymin + paste_y
            # Filter formula blocks outside the graph
            if any([x1 < 0, y1 < 0]) or any([x0 > new_width, y0 > new_height]):
                continue
            else:
                adjusted_mfdetrec_res.append({
                    "bbox": [x0, y0, x1, y1],
                })

        # OCR recognition
        ocr_res = ocr_model.ocr(
            new_image, mfd_res=adjusted_mfdetrec_res)[0]

        # Integration results
        if ocr_res:
            for box_ocr_res in ocr_res:
                p1, p2, p3, p4 = box_ocr_res[0]
                text, score = box_ocr_res[1]

                # Convert the coordinates back to the original coordinate system
                p1 = [p1[0] - paste_x + xmin, p1[1] - paste_y + ymin]
                p2 = [p2[0] - paste_x + xmin, p2[1] - paste_y + ymin]
                p3 = [p3[0] - paste_x + xmin, p3[1] - paste_y + ymin]
                p4 = [p4[0] - paste_x + xmin, p4[1] - paste_y + ymin]

                layout_res.append({
                    'category_type': 'text',
                    'poly': p1 + p2 + p3 + p4,
                    'score': round(score, 2),
                    'text': text,
                })

    ocr_cost = round(time.time() - ocr_start, 2)
    print(f"ocr cost: {ocr_cost}")
    output_file = "output/page_res.json"
    save_results_to_json(pdf_extract_res, output_file)
    return pdf_extract_res


extract_single_image(
    image=r"E:\contest\2025计算机应用能力大赛\2024上海大赛文档模板\2024上海大赛文档模板\doc_extract\assets\example\textbook.jpg")
