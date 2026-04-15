ocr_config = {

    "model": "ocr_ppocr",

    "lang": "ch",
    "show_log": True,
    "det_model_dir": "models/OCR/PaddleOCR/det/ch_PP-OCRv4_det",
    "rec_model_dir": "models/OCR/PaddleOCR/rec/ch_PP-OCRv4_rec",
    "det_db_box_thresh": 0.3

}
mfd_config = {

    'img_size': 1280,
    'conf_thres': 0.25,
    'iou_thres': 0.45,
    'batch_size': 1,
    'model_path': 'models/formula_detection/YOLO/yolo_v8_ft.pt',
    'visualize': True
}
mfr_config = {
    "model": "formula_recognition_unimernet",

    "cfg_path": r"models\formula_recognition\unimernet_tiny\unimernet_tiny.yaml",
    "model_path": r"models\formula_recognition\unimernet_tiny",
    "visualize": False

}
