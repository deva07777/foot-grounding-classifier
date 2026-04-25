from .occlusion_handler import VISIBILITY_THRESHOLDS

def compute_confidence_score(
    visibility_score: float,
    person_detection_conf: float,
    floor_estimation_conf: float,
    image_quality: dict,
    used_fallback: bool,
    is_extrapolated: bool
) -> tuple[float, list]:
    notes = []
    
    kp_conf = visibility_score * 0.35
    det_conf = person_detection_conf * 0.25
    floor_conf = floor_estimation_conf * 0.25
    base = 0.15
    
    score = kp_conf + det_conf + floor_conf + base
    
    if not image_quality.get("quality_ok", True):
        penalty = 0.15
        score -= penalty
        notes.append(f"Image quality penalty: blur={image_quality.get('blur_score', 0):.1f}, "
                     f"brightness={image_quality.get('brightness', 0):.1f}")
    
    if used_fallback:
        score -= 0.20
        notes.append("Knee angle fallback used (feet not visible).")
    
    if is_extrapolated:
        score -= 0.15
        notes.append("Heel/toe positions extrapolated from ankle; not directly detected.")
    
    if visibility_score < VISIBILITY_THRESHOLDS["uncertain"]:
        score -= 0.10
        notes.append(f"Low foot visibility score: {visibility_score:.2f}")
    
    score = round(max(0.0, min(1.0, score)), 3)
    
    if score >= 0.80:
        notes.insert(0, "High confidence classification.")
    elif score >= 0.55:
        notes.insert(0, "Moderate confidence - visual verification recommended.")
    else:
        notes.insert(0, "Low confidence - result may be unreliable.")
    
    return score, notes

def is_cross_limb_posture(landmarks, side, person_height_px):
    if not landmarks or not person_height_px:
        return False
    
    if side.upper() == "RIGHT":
        ankle_y = landmarks.get("RIGHT_ANKLE", {}).get("y", None)
        opposite_knee_y = landmarks.get("LEFT_KNEE", {}).get("y", None)
        opposite_knee_vis = landmarks.get("LEFT_KNEE", {}).get("visibility", 0)
    else:
        ankle_y = landmarks.get("LEFT_ANKLE", {}).get("y", None)
        opposite_knee_y = landmarks.get("RIGHT_KNEE", {}).get("y", None)
        opposite_knee_vis = landmarks.get("RIGHT_KNEE", {}).get("visibility", 0)

    if ankle_y is None or opposite_knee_y is None:
        return False
    if opposite_knee_vis < 0.4:
        return False

    vertical_distance = abs(ankle_y - opposite_knee_y)
    return vertical_distance < (person_height_px * 0.12)

def classify_foot(
    side: str,
    contact_data: dict, 
    visibility: dict, 
    foot_angle: float, 
    knee_angle: float,
    used_extrapolated: bool = False,
    landmarks: dict = None,
    person_height_px: float = None,
    camera_angle: str = "side_profile"
) -> dict:
    
    # FIX 6: Baggy Clothing visibility gate
    indiv = visibility.get("individual_scores", {})
    ankle_vis = indiv.get("ankle", 0)
    heel_vis = indiv.get("heel", 0)
    toe_vis = indiv.get("toe", 0)
    knee_vis = indiv.get("knee", 0)

    if visibility.get("clothing_occluded", max(ankle_vis, heel_vis, toe_vis) < 0.25):
        return {
            "classification": "Unknown",
            "confidence": 0.0,
            "fallback_used": False,
            "reasoning": "Feet not visible — long clothing occlusion detected. Unable to classify foot grounding. Recommend: image from angle showing feet below clothing hemline."
        }

    foot_keypoints_visible = (heel_vis > 0.4 or toe_vis > 0.4 or ankle_vis > 0.4)
    
    if camera_angle == "top_down":
        return {
            "classification": "Unknown", 
            "confidence": 0.3, 
            "fallback_used": False, 
            "reasoning": "top_down_camera_detected: geometry overrides disabled"
        }

    if not foot_keypoints_visible:
        if knee_vis < 0.3:
            return {"classification": "Unknown", "confidence": 0.0, "fallback_used": False, "reasoning": "Foot limbs not detected."}
        
        if knee_angle is not None:
            if 80 <= knee_angle <= 100:
                cls = "Fully Grounded"
                conf = 0.5
            elif 100 < knee_angle <= 130:
                cls = "Partially Grounded"
                conf = 0.4
            else:
                cls = "Unknown"
                conf = 0.3
            return {"classification": cls, "confidence": conf, "fallback_used": True, "reasoning": "Inferred from knee angle."}
        
        return {"classification": "Unknown", "confidence": 0.0, "fallback_used": False, "reasoning": "Not visible and no fallback available."}

    heel_state = contact_data.get("heel_contact", "unknown")
    toe_state = contact_data.get("toe_contact", "unknown")
    midfoot_state = contact_data.get("midfoot_contact", "unknown")
    dorsi_angle = contact_data.get("dorsiflexion_angle_deg")

    toe_notes = ""
    heel_dist_px = contact_data.get("heel_floor_distance_px", 0.0)
    toe_dist_px = contact_data.get("toe_floor_distance_px", 0.0)
    
    is_flat_dorsi = (dorsi_angle is not None and 55.0 <= dorsi_angle <= 110.0)
    
    # Only apply pointed shoe artifact check if the foot is NOT structurally flat
    if toe_dist_px < heel_dist_px and toe_state in ["contact", "near"] and not is_flat_dorsi:
        if toe_state == "contact":
            toe_state = "near"
        elif toe_state == "near":
            toe_state = "none"
        toe_notes = " [Toe below heel — possible pointed shoe artifact, toe contact downgraded]"

    # BUG 1 HARD RULE: All contacts none -> Not Grounded, STOP immediately.
    if heel_state == "none" and midfoot_state == "none" and toe_state == "none":
        reason_str = "Heel: none, Mid: none, Toe: none. [Hard rule: Not Grounded]"
        comp_score = visibility.get("composite_score", 1.0)
        conf = round(max(0.0, comp_score * 0.9), 3)
        if knee_vis < 0.3 and foot_keypoints_visible:
            reason_str += " [knee occluded - classified from foot keypoints only]"
        if used_extrapolated: conf *= 0.8
        return {
            "classification": "Not Grounded",
            "confidence": conf,
            "fallback_used": False,
            "reasoning": reason_str
        }

    heel_dist_ratio = contact_data.get("heel_distance_ratio", 1.0)
    toe_dist_ratio = contact_data.get("toe_distance_ratio", 1.0)

    effective_angle = None
    if foot_angle is not None:
        effective_angle = min(abs(foot_angle % 180), abs(180 - abs(foot_angle % 180)))

    # Apply Geometry Override to underlying contact states
    overridden = False
    # BUG 1 FIX: Only trigger if at least ONE contact is already "contact"
    if camera_angle == "side_profile" and (heel_state == "contact" or toe_state == "contact"):
        def apply_geometry_override(contact_state, eff_angle, dorsiflexion, distance_ratio):
            if eff_angle is None or dorsiflexion is None:
                return contact_state, False
            flat_geometry = (eff_angle < 15.0 and 55.0 <= dorsiflexion <= 110.0)
            reasonable_distance = distance_ratio < 0.08
            
            if flat_geometry and reasonable_distance:
                if contact_state in ["none", "near"]:
                    return "contact", True
            return contact_state, False

        heel_state, h_over = apply_geometry_override(heel_state, effective_angle, dorsi_angle, heel_dist_ratio)
        toe_state, t_over = apply_geometry_override(toe_state, effective_angle, dorsi_angle, toe_dist_ratio)
        
        if h_over or t_over:
            overridden = True

    heel_grounded = (heel_state == "contact")
    toe_grounded = (toe_state == "contact")
    midfoot_grounded = (midfoot_state == "contact")

    cross_limb = is_cross_limb_posture(landmarks, side, person_height_px)
    
    if heel_grounded and toe_grounded:
        classification = "Fully Grounded"
    elif heel_grounded or toe_grounded or midfoot_grounded:
        classification = "Partially Grounded"
    else:
        if cross_limb:
            classification = "Partially Grounded"
        else:
            classification = "Not Grounded"

    penalty = 0.0
    if not overridden and (heel_state == "near" or toe_state == "near"):
        classification = "Partially Grounded"
        penalty += 0.15

    if foot_angle is not None:
        if effective_angle > 35 and classification == "Fully Grounded":
            classification = "Partially Grounded"
            penalty += 0.1

    dorsi_notes = ""
    if dorsi_angle is not None and not overridden:
        if 55.0 <= dorsi_angle <= 110.0:
            pass # Keep Fully Grounded if applicable
        elif (45.0 <= dorsi_angle < 55.0) or (110.0 < dorsi_angle <= 120.0):
            if classification == "Fully Grounded":
                classification = "Partially Grounded"
                penalty += 0.1
            dorsi_notes = f" (Dorsiflexion angle {dorsi_angle:.1f}° indicates non-flat foot posture)"
        elif dorsi_angle < 45.0 or dorsi_angle > 120.0:
            if classification == "Fully Grounded":
                classification = "Partially Grounded"
                penalty += 0.15
            dorsi_notes = f" (Dorsiflexion angle {dorsi_angle:.1f}° indicates non-flat foot posture)"
            
    base_conf = 0.9 - penalty
    if used_extrapolated:
        base_conf *= 0.8
        
    comp_score = visibility.get("composite_score", 1.0)
    
    visibility_notes = ""
    if knee_vis < 0.3 and foot_keypoints_visible:
        visibility_notes = " [knee occluded - classified from foot keypoints only]"
    elif knee_vis < 0.5:
        base_conf *= 0.5
        visibility_notes = " [Low knee visibility]"
        
    if comp_score < 0.35 and heel_state == "none" and toe_state == "none":
        classification = "Unknown"
        base_conf *= 0.6
        visibility_notes += " [Occluded/Tucked]"

    if cross_limb:
        base_conf -= 0.10
        visibility_notes += " [cross_limb_posture_detected: ankle near opposite knee]"

    # BUG 1 FIX: Reasoning text must reflect raw contact state
    raw_heel = contact_data.get("heel_contact", "unknown")
    raw_mid = contact_data.get("midfoot_contact", "unknown")
    raw_toe = contact_data.get("toe_contact", "unknown")
    reason_str = f"Heel: {raw_heel}, Mid: {raw_mid}, Toe: {raw_toe}."
    
    if overridden:
        reason_str += " [geometry_override: flat foot confirmed]"
        base_conf -= 0.05
    if effective_angle is not None:
        reason_str += f" Eff Angle: {effective_angle:.1f}°."
    reason_str += dorsi_notes
    reason_str += visibility_notes
    reason_str += toe_notes

    # BUG 2 FIX: Confidence floor
    if comp_score > 0.60 and visibility.get("can_classify", True) and not used_extrapolated:
        if base_conf < 0.65:
            base_conf = 0.65

    return {
        "classification": classification,
        "confidence": round(max(0.0, min(1.0, base_conf)), 3),
        "fallback_used": False,
        "reasoning": reason_str
    }

def aggregate_person_classification(left_foot: dict, right_foot: dict) -> dict:
    l_class = left_foot["classification"]
    r_class = right_foot["classification"]
    
    if l_class == "Unknown" and r_class == "Unknown":
        return {
            "classification": "Unknown",
            "confidence": 0.0,
            "reasoning": "Both feet have insufficient visibility data."
        }
    
    if l_class == "Unknown" or r_class == "Unknown":
        known = right_foot if l_class == "Unknown" else left_foot
        return {
            "classification": known["classification"],
            "confidence": round(known["confidence"] * 0.7, 3),
            "reasoning": f"Only one foot detected. Classified based on known foot."
        }
    
    if l_class == "Fully Grounded" and r_class == "Fully Grounded":
        person_class = "Fully Grounded"
    elif l_class == "Not Grounded" and r_class == "Not Grounded":
        person_class = "Not Grounded"
    elif "Partially Grounded" in [l_class, r_class]:
        person_class = "Partially Grounded"
    else:
        person_class = "Partially Grounded"
    
    avg_confidence = (left_foot["confidence"] + right_foot["confidence"]) / 2
    
    return {
        "classification": person_class,
        "confidence": round(avg_confidence, 3),
        "reasoning": f"L: {l_class} | R: {r_class}"
    }
