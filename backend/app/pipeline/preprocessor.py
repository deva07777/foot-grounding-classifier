import cv2
import numpy as np

TARGET_SIZE = 640

def preprocess_image(image_path: str) -> tuple[np.ndarray, dict]:
    """
    Load and preprocess image for inference.
    Returns: (processed_array, metadata_dict)
    """
    img = cv2.imread(image_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    original_h, original_w = img_rgb.shape[:2]
    
    # Letterbox resize: maintain aspect ratio
    scale = TARGET_SIZE / max(original_h, original_w)
    new_w = int(original_w * scale)
    new_h = int(original_h * scale)
    
    resized = cv2.resize(img_rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    
    # Pad to TARGET_SIZE x TARGET_SIZE
    pad_h = TARGET_SIZE - new_h
    pad_w = TARGET_SIZE - new_w
    top, bottom = pad_h // 2, pad_h - pad_h // 2
    left, right = pad_w // 2, pad_w - pad_w // 2
    
    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right,
        cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    
    metadata = {
        "original_size": (original_w, original_h),
        "scale": scale,
        "padding": (top, left),
        "processed_size": (TARGET_SIZE, TARGET_SIZE)
    }
    
    # Normalize to [0, 1] removed
    return padded, metadata

def assess_image_quality(img: np.ndarray) -> dict:
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    
    # Blur score (Laplacian variance)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    
    # Brightness
    brightness = float(gray.mean())
    
    # Contrast
    contrast = float(gray.std())
    
    return {
        "blur_score": blur_score,
        "brightness": brightness,
        "contrast": contrast,
        "quality_ok": bool(blur_score > 50 and 30 < brightness < 220 and contrast > 20)
    }
