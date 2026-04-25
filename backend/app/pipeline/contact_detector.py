import numpy as np

CONTACT_THRESHOLD_RATIO = 0.03
NEAR_CONTACT_RATIO = 0.07

def compute_contact(keypoint_y: float, floor_y: float, img_h: int, z_delta: float = None) -> dict:
    """Determine if a keypoint is in contact with the floor."""
    if keypoint_y is None or floor_y is None:
        return {"contact_state": "unknown", "distance_px": 0.0, "distance_ratio": 0.0, "contact_confidence": 0.0}

    if z_delta is not None and z_delta > 0.25:
        return {
            "contact_state": "unknown",
            "distance_px": 0.0,
            "distance_ratio": 0.0,
            "contact_confidence": 0.0,
            "warning": "foot_orientation_toward_camera"
        }

    distance_px = floor_y - keypoint_y
    distance_ratio = distance_px / img_h
    
    if distance_ratio <= CONTACT_THRESHOLD_RATIO:
        contact = "contact"
        contact_confidence = 1.0 if distance_ratio < 0 else 1.0 - (distance_ratio / CONTACT_THRESHOLD_RATIO)
    elif distance_ratio <= NEAR_CONTACT_RATIO:
        contact = "near"
        contact_confidence = 0.5
    else:
        contact = "none"
        contact_confidence = 0.0
        
    if z_delta is not None and z_delta > 0.15:
        contact_confidence = min(contact_confidence, 0.5)
        
    return {
        "contact_state": contact,
        "distance_px": float(distance_px),
        "distance_ratio": float(distance_ratio),
        "contact_confidence": float(contact_confidence)
    }

def compute_foot_angle(heel: dict, toe: dict) -> float:
    """Compute the angle of the foot segment relative to horizontal (floor)."""
    if not heel or not toe:
        return None
    
    dx = toe.get("x", 0) - heel.get("x", 0)
    dy = toe.get("y", 0) - heel.get("y", 0)
    
    if dx == 0 and dy == 0:
        return 0.0
    
    angle_deg = np.degrees(np.arctan2(dy, dx))
    return float(angle_deg)

def compute_knee_angle(hip: dict, knee: dict, ankle: dict) -> float:
    """Compute the angle at the knee joint."""
    if not all([hip, knee, ankle]):
        return None
    
    v1 = np.array([hip["x"] - knee["x"], hip["y"] - knee["y"]])
    v2 = np.array([ankle["x"] - knee["x"], ankle["y"] - knee["y"]])
    
    norm1 = np.linalg.norm(v1)
    norm2 = np.linalg.norm(v2)
    
    if norm1 < 1e-6 or norm2 < 1e-6:
        return None
        
    cos_angle = np.dot(v1, v2) / (norm1 * norm2)
    angle_deg = np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0)))
    
    return float(angle_deg)

def compute_dorsiflexion_angle(knee: dict, ankle: dict, toe: dict) -> float:
    """Compute the angle between shin (knee->ankle) and foot (ankle->toe)."""
    if not all([knee, ankle, toe]):
        return None
        
    v1 = np.array([ankle["x"] - knee["x"], ankle["y"] - knee["y"]])
    v2 = np.array([toe["x"] - ankle["x"], toe["y"] - ankle["y"]])
    
    norm1 = np.linalg.norm(v1)
    norm2 = np.linalg.norm(v2)
    
    if norm1 < 1e-6 or norm2 < 1e-6:
        return None
        
    cos_angle = np.dot(v1, v2) / (norm1 * norm2)
    angle_deg = np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0)))
    
    return float(angle_deg)

def check_inclined_surface(heel: dict, toe: dict, floor_y: float, img_h: int) -> tuple[bool, str]:
    """Identify if a foot is on a slanted surface (footrest/ramp)."""
    if not heel or not toe or floor_y is None:
        return False, None
    
    heel_dist = floor_y - heel["y"]
    toe_dist = floor_y - toe["y"]
    vertical_separation = abs(heel["y"] - toe["y"])

    # Significant heel-toe height difference but both near floor
    heel_near_floor = heel_dist < img_h * 0.03  # heel on floor
    toe_elevated = img_h * 0.03 < toe_dist < img_h * 0.12
    inclined = vertical_separation > img_h * 0.04

    if heel_near_floor and toe_elevated and inclined:
        return True, "inclined_surface_detected"
    return False, None
