import cv2
import numpy as np

def estimate_floor(img: np.ndarray, landmarks: dict, person_bbox: list, method: str = "auto") -> dict:
    img_h = img.shape[0]
    
    candidate_ys = []
    for key in ["LEFT_HEEL", "RIGHT_HEEL", "LEFT_FOOT_INDEX", "RIGHT_FOOT_INDEX"]:
        lm = landmarks.get(key)
        if lm and lm.get("visibility", 0) > 0.5:
            candidate_ys.append(lm["y"])
            
    if candidate_ys:
        floor_y = max(candidate_ys)
        confidence = 0.85
    else:
        floor_y = img_h * 0.95
        confidence = 0.3
        
    FLOOR_TOLERANCE = img_h * 0.025
    
    return {
        "floor_y_px": float(floor_y),
        "floor_slope": 0.0,
        "floor_intercept": float(floor_y),
        "floor_y_upper": float(floor_y - FLOOR_TOLERANCE),
        "floor_y_lower": float(floor_y + FLOOR_TOLERANCE),
        "method": "heuristic_flat",
        "confidence": float(confidence),
        "tolerance_px": float(FLOOR_TOLERANCE)
    }
