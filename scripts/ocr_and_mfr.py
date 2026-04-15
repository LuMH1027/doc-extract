# -*- encoding: utf-8 -*-
# @Author: SWHL
# @Contact: liekkaskono@163.com
import time
from ocr.rapidocr import RapidOCR
from PIL import Image
engine = RapidOCR()

# img_url = r"DocLayout-YOLO-main\assets\example\exam_paper.jpg"
# result = engine(img_url)
# print(result)

# result.vis("vis_result.jpg")
image = ""  # PIL.Image.Image

layout_model_names = {0: 'title', 1: 'plain text', 2: 'abandon', 3: 'figure', 4: 'figure_caption',
                      5: 'table', 6: 'table_caption', 7: 'table_footnote', 8: 'isolate_formula', 9: 'formula_caption'}
mfd_model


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


def ocr_and_tsr(pdf_extract_res, image):

    layout_res = pdf_extract_res['layout_dets']
    pil_img = image.copy()

    ocr_res_list = []
    table_res_list = []
    page_mfdetrec_res = []

    for res in layout_res:
        if res['category_type'] in mfd_model.names.values():
            page_mfdetrec_res.append({
                "bbox": [int(res['poly'][0]), int(res['poly'][1]),
                         int(res['poly'][4]), int(res['poly'][5])],
            })
        elif res['category_type'] in [layout_model_names[cid] for cid in [0, 1, 2, 4, 6, 7]]:
            ocr_res_list.append(res)
        elif res['category_type'] in [layout_model_names[5]]:
            table_res_list.append(res)

    ocr_start = time.time()
    # Process each area that requires OCR processing
    for res in ocr_res_list:
        new_image, useful_list = crop_img(
            res, pil_img, padding_x=25, padding_y=25)
        paste_x, paste_y, xmin, ymin, xmax, ymax, new_width, new_height = useful_list
        # Adjust the coordinates of the formula area
        adjusted_mfdetrec_res = []
        for mf_res in page_mfdetrec_res:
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
        ocr_res = engine.ocr(new_image, mfd_res=adjusted_mfdetrec_res)[0]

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
    return pdf_extract_res
