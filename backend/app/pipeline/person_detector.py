from ultralytics import YOLO
import numpy as np

def compute_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interArea = max(0, xB - xA) * max(0, yB - yA)

    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

    if float(boxAArea + boxBArea - interArea) == 0.0:
        return 0.0
    iou = interArea / float(boxAArea + boxBArea - interArea)
    return iou

def detect_persons(img: np.ndarray, conf_threshold: float = 0.60) -> list[dict]:
    model = YOLO("yolov8n.pt")
    
    def run_inference(image, conf):
        results = model(image, classes=[0], conf=conf)
        raw_persons = []
        for box in results[0].boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf_val = float(box.conf[0])
            raw_persons.append({
                "bbox": [int(x1), int(y1), int(x2), int(y2)],
                "confidence": conf_val,
                "area": (x2 - x1) * (y2 - y1)
            })
            
        raw_persons.sort(key=lambda p: p["confidence"], reverse=True)
        persons = []
        for p in raw_persons:
            keep = True
            for kept_p in persons:
                if compute_iou(p["bbox"], kept_p["bbox"]) > 0.40:
                    keep = False
                    break
            if keep:
                persons.append(p)
                
        return sorted(persons, key=lambda p: p["area"], reverse=True)

    persons = run_inference(img, conf_threshold)
    if not persons:
        persons = run_inference(img, 0.45)
        
    if not persons:
        h, w = img.shape[:2]
        top_h = int(h * 0.4)
        top_img = img[:top_h, :]
        persons = run_inference(top_img, 0.45)
            
    if not persons:
        raise ValueError("No person detected — try better lighting or different angle")
        
    return persons
