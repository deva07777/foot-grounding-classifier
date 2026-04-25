import math

def detect_camera_angle(landmarks: dict) -> tuple[str, float]:
    """Detect camera angle based on torso perspective."""
    left_shoulder = landmarks.get("LEFT_SHOULDER")
    right_shoulder = landmarks.get("RIGHT_SHOULDER")
    left_hip = landmarks.get("LEFT_HIP")
    right_hip = landmarks.get("RIGHT_HIP")

    if not all([left_shoulder, right_shoulder, left_hip, right_hip]):
        return "unknown", 0.5

    # Midpoints
    shoulder_mid_x = (left_shoulder["x"] + right_shoulder["x"]) / 2
    shoulder_mid_y = (left_shoulder["y"] + right_shoulder["y"]) / 2
    hip_mid_x = (left_hip["x"] + right_hip["x"]) / 2
    hip_mid_y = (left_hip["y"] + right_hip["y"]) / 2

    # Aspect ratios and width/height comparison
    shoulder_width_px = abs(left_shoulder["x"] - right_shoulder["x"])
    torso_height_px = abs(shoulder_mid_y - hip_mid_y)

    if torso_height_px < shoulder_width_px * 0.3:
        return "top_down", 0.9
    elif torso_height_px < shoulder_width_px * 0.7:
        return "elevated_angle", 0.7
    else:
        return "side_profile", 0.9
