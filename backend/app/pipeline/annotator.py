import cv2
import numpy as np
import base64

COLOR_MAP = {
    "Fully Grounded":     (0, 200, 83),      # Green
    "Partially Grounded": (0, 214, 255),     # Yellow (BGR) -> (0, 214, 255) in BGR is yellow
    "Not Grounded":       (0, 0, 213),       # Red
    "Unknown":            (158, 158, 158),   # Grey
    "contact":            (0, 200, 83),
    "near":               (0, 214, 255),
    "none":               (0, 0, 213),
}

def annotate_image(img: np.ndarray, prediction: dict) -> np.ndarray:
    annotated = img.copy()
    
    for person in prediction.get("persons", []):
        floor_y = int(person["floor_estimation"]["floor_y_px"])
        cv2.line(annotated, (0, floor_y), (img.shape[1], floor_y), (255, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(annotated, "Floor Estimate", (10, floor_y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        
        x1, y1, x2, y2 = person["bounding_box"]
        label = person["classification"]["label"]
        color = COLOR_MAP.get(label, (200, 200, 200))
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        
        conf = person["classification"]["confidence"]
        cv2.putText(annotated, f"Person {person['person_id']}: {label} {conf:.0%}",
                    (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        for side, foot_data in person.get("feet", {}).items():
            for kp_name, kp in foot_data.get("keypoints", {}).items():
                if kp is None or "x" not in kp:
                    continue
                x, y = int(kp["x"]), int(kp["y"])
                
                if kp_name == "heel":
                    state = foot_data["contact"]["heel_contact"]
                elif kp_name == "toe":
                    state = foot_data["contact"]["toe_contact"]
                else:
                    state = None
                
                kp_color = COLOR_MAP.get(state, (200, 200, 200))
                cv2.circle(annotated, (x, y), 8, kp_color, -1)
                cv2.circle(annotated, (x, y), 8, (255, 255, 255), 2)
                
                if kp.get("extrapolated"):
                    cv2.putText(annotated, "E", (x + 10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
        
        # Info panel
        panel_w, panel_h = 250, 100
        overlay = annotated.copy()
        cv2.rectangle(overlay, (10, 10), (10 + panel_w, 10 + panel_h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, annotated, 0.4, 0, annotated)
        cv2.putText(annotated, f"Class: {label}", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        idx = 50
        for side, foot_data in person.get("feet", {}).items():
            l_class = foot_data["classification"]
            cv2.putText(annotated, f"{side.upper()}: {l_class}", (20, idx), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            idx += 20
            
    return annotated

def image_to_base64(img: np.ndarray) -> str:
    _, buffer = cv2.imencode('.png', cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    b64 = base64.b64encode(buffer).decode('utf-8')
    return f"data:image/png;base64,{b64}"
