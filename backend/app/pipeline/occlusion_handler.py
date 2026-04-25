VISIBILITY_THRESHOLDS = {
    "reliable":    0.75,
    "uncertain":   0.40,
    "occluded":    0.20,
    "absent":      0.0
}

def assess_foot_visibility(landmarks: dict, side: str) -> dict:
    prefix = side.upper()
    
    scores = {
        "ankle": landmarks.get(f"{prefix}_ANKLE", {}).get("visibility", 0),
        "heel":  landmarks.get(f"{prefix}_HEEL",  {}).get("visibility", 0),
        "toe":   landmarks.get(f"{prefix}_FOOT_INDEX", {}).get("visibility", 0),
        "knee":  landmarks.get(f"{prefix}_KNEE",  {}).get("visibility", 0),
    }
    
    weights = {"ankle": 0.25, "heel": 0.35, "toe": 0.30, "knee": 0.10}
    composite = sum(scores[k] * weights[k] for k in weights)
    
    if composite >= VISIBILITY_THRESHOLDS["reliable"]:
        status = "visible"
    elif composite >= VISIBILITY_THRESHOLDS["uncertain"]:
        status = "partially_visible"
    elif composite >= VISIBILITY_THRESHOLDS["occluded"]:
        status = "occluded"
    else:
        status = "not_detected"
    
    return {
        "status": status,
        "composite_score": round(composite, 3),
        "individual_scores": scores,
        "can_classify": composite >= VISIBILITY_THRESHOLDS["occluded"]
    }

def extrapolate_heel_toe(ankle: dict, knee: dict, img_h: int, person_height_px: float = None, person_bbox: list = None) -> tuple[dict, dict]:
    """When heel/toe are not detected, estimate positions geometrically."""
    if not ankle or not knee:
        return None, None
        
    foot_length_px = abs(knee.get("y", 0) - ankle.get("y", 0)) * 0.45
    
    # FIX 8: Clamp maximum extrapolation distance
    clamped = False
    if person_height_px is not None:
        MAX_EXTRAPOLATION_PX = person_height_px * 0.10
        if foot_length_px > MAX_EXTRAPOLATION_PX:
            foot_length_px = MAX_EXTRAPOLATION_PX
            clamped = True
    
    dx = ankle.get("x", 0) - knee.get("x", 0)
    dy = ankle.get("y", 0) - knee.get("y", 0)
    mag = (dx**2 + dy**2) ** 0.5
    
    if mag < 1e-6:
        return None, None
    
    ux, uy = dx / mag, dy / mag
    
    def clamp_to_bbox(pt, bbox):
        if not bbox: return pt, False
        x1, y1, x2, y2 = bbox
        new_pt = pt.copy()
        clamped_local = False
        if pt["x"] < x1: new_pt["x"] = x1; clamped_local = True
        if pt["x"] > x2: new_pt["x"] = x2; clamped_local = True
        if pt["y"] < y1: new_pt["y"] = y1; clamped_local = True
        if pt["y"] > y2: new_pt["y"] = y2; clamped_local = True
        return new_pt, clamped_local

    heel_raw = {
        "x": ankle["x"] + ux * foot_length_px * 0.2,
        "y": ankle["y"] + uy * foot_length_px * 0.2,
        "visibility": min(ankle.get("visibility", 0) * 0.5, 0.5), # Fix 8 penalty
        "extrapolated": True
    }
    
    toe_raw = {
        "x": ankle["x"] + ux * foot_length_px * 0.8,
        "y": ankle["y"] + uy * foot_length_px * 0.8,
        "visibility": min(ankle.get("visibility", 0) * 0.5, 0.5), # Fix 8 penalty
        "extrapolated": True
    }
    
    heel, h_clamp = clamp_to_bbox(heel_raw, person_bbox)
    toe, t_clamp = clamp_to_bbox(toe_raw, person_bbox)
    
    stb = "low" if (clamped or h_clamp or t_clamp) else "normal"
    heel["extrapolation_stability"] = stb
    toe["extrapolation_stability"] = stb
    
    return heel, toe
