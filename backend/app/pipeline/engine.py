import time
from typing import Dict, Any

from .preprocessor import preprocess_image, assess_image_quality
from .person_detector import detect_persons
from .pose_estimator import PoseEstimator
from .floor_estimator import estimate_floor
from .contact_detector import compute_contact, compute_foot_angle, compute_knee_angle, compute_dorsiflexion_angle, check_inclined_surface
from .occlusion_handler import assess_foot_visibility, extrapolate_heel_toe
from .classifier import classify_foot, aggregate_person_classification, compute_confidence_score
from .camera_angle_detector import detect_camera_angle
from .annotator import annotate_image, image_to_base64

# Global instances (lazy loading strategy)
pose_estimator_instance = None

def get_pose_estimator():
    global pose_estimator_instance
    if pose_estimator_instance is None:
        pose_estimator_instance = PoseEstimator()
    return pose_estimator_instance

def run_pipeline(image_path: str, options: dict) -> Dict[str, Any]:
    start_time = time.time()
    
    # 1. Preprocess
    img, metadata = preprocess_image(image_path)
    img_h, img_w = img.shape[:2]
    quality = assess_image_quality(img)
    
    # 2. Person Detection
    persons_det = detect_persons(img)
    if options.get("primary_only", False) and persons_det:
        persons_det = [persons_det[0]]
    else:
        persons_det = persons_det[:options.get("max_persons", 5)]
        
    pose_est = get_pose_estimator()
    
    persons_result = []
    seen_ankles = []
    
    for idx, p in enumerate(persons_det):
        # 3. Pose Estimation (Full Frame for accurate detection context)
        pose_res = pose_est.extract_keypoints(img)
        landmarks = pose_res.get("landmarks", {})
        
        def validate_keypoints_in_bbox(landmarks_dict, bbox):
            bx1, by1, bx2, by2 = bbox
            b_margin = (bx2 - bx1) * 0.10  # 10% tolerance margin
            for _, lm in landmarks_dict.items():
                if not (bx1 - b_margin <= lm["x"] <= bx2 + b_margin and
                        by1 - b_margin <= lm["y"] <= by2 + b_margin):
                    lm["visibility"] *= 0.3
                    lm["out_of_bbox"] = True
            return landmarks_dict
            
        landmarks = validate_keypoints_in_bbox(landmarks, p["bbox"])
        
        if not landmarks:
            continue
            
        # Duplicate pose filter
        l_ankle = landmarks.get("LEFT_ANKLE")
        r_ankle = landmarks.get("RIGHT_ANKLE")
        
        is_duplicate = False
        for seen_l, seen_r in seen_ankles:
            l_match = l_ankle and seen_l and abs(l_ankle["x"] - seen_l["x"]) <= 10 and abs(l_ankle["y"] - seen_l["y"]) <= 10
            r_match = r_ankle and seen_r and abs(r_ankle["x"] - seen_r["x"]) <= 10 and abs(r_ankle["y"] - seen_r["y"]) <= 10
            if (l_ankle and l_match) or (r_ankle and r_match):
                is_duplicate = True
                break
                
        if is_duplicate:
            continue
            
        seen_ankles.append((l_ankle, r_ankle))
            
        # 3.5 Camera Angle & Scale Detection (Fix 4)
        cam_angle, cam_conf = detect_camera_angle(landmarks)
        person_height_px = p["bbox"][3] - p["bbox"][1]

        # 4 & 5. Floor Estimation
        floor_est = estimate_floor(img, landmarks, p["bbox"], method=options.get("floor_estimation_method", "auto"))
        
        def get_floor_y_at(kp: dict) -> float:
            if not kp: return floor_est.get("floor_y_px", 0.0)
            return floor_est.get("floor_slope", 0.0) * kp["x"] + floor_est.get("floor_intercept", 0.0)

        feet_data = {}
        for side in ["left", "right"]:
            prefix = side.upper()
            vis = assess_foot_visibility(landmarks, side)
            
            ankle = landmarks.get(f"{prefix}_ANKLE")
            heel = landmarks.get(f"{prefix}_HEEL")
            toe = landmarks.get(f"{prefix}_FOOT_INDEX")
            knee = landmarks.get(f"{prefix}_KNEE")
            hip = landmarks.get(f"{prefix}_HIP")
            
            used_extrapolated = False
            
            clothing_occluded = max(vis["individual_scores"].get("ankle", 0), 
                                    vis["individual_scores"].get("heel", 0), 
                                    vis["individual_scores"].get("toe", 0)) < 0.25
            vis["clothing_occluded"] = clothing_occluded
            
            # Extrapolation logic
            if vis["status"] in ["not_detected", "occluded"] and not clothing_occluded:
                if ankle and knee:
                    ex_heel, ex_toe = extrapolate_heel_toe(ankle, knee, img_h, person_height_px, p["bbox"])
                    if ex_heel and ex_toe:
                        heel, toe = ex_heel, ex_toe
                        used_extrapolated = True
                        vis["can_classify"] = True
            
            # Angles
            foot_angle = compute_foot_angle(heel, toe) if heel and toe else None
            knee_angle = compute_knee_angle(hip, knee, ankle) if hip and knee and ankle else None
            
            # Dorsiflexion Angle
            dorsiflexion_angle = compute_dorsiflexion_angle(knee, ankle, toe)

            # Midfoot
            midfoot = None
            if ankle and heel:
                midfoot = {"x": (ankle["x"] + heel["x"]) / 2.0, "y": (ankle["y"] + heel["y"]) / 2.0}
            
            # Dynamic Floor Contact
            z_delta = abs(heel.get("z", 0) - toe.get("z", 0)) if (heel and toe and "z" in heel and "z" in toe) else None
            
            midfoot_contact = compute_contact(midfoot["y"] if midfoot else None, get_floor_y_at(midfoot), img_h, z_delta)
            heel_contact = compute_contact(heel["y"] if heel else None, get_floor_y_at(heel), img_h, z_delta)
            toe_contact = compute_contact(toe["y"] if toe else None, get_floor_y_at(toe), img_h, z_delta)
            
            # FIX 7: Inclined Surface Override
            is_inclined, inclined_note = check_inclined_surface(heel, toe, get_floor_y_at(heel), img_h)
            if is_inclined:
                toe_contact["contact_state"] = "contact"
                vis["inclined_surface"] = True
            
            foot_contact = {
                "heel_contact": heel_contact["contact_state"],
                "midfoot_contact": midfoot_contact["contact_state"],
                "toe_contact": toe_contact["contact_state"],
                "heel_floor_distance_px": heel_contact["distance_px"],
                "toe_floor_distance_px": toe_contact["distance_px"],
                "heel_distance_ratio": heel_contact.get("distance_ratio", 1.0),
                "midfoot_distance_ratio": midfoot_contact.get("distance_ratio", 1.0),
                "toe_distance_ratio": toe_contact.get("distance_ratio", 1.0),
                "foot_angle_deg": foot_angle,
                "dorsiflexion_angle_deg": dorsiflexion_angle
            }
            
            # Classification
            foot_class = classify_foot(
                side, 
                foot_contact, 
                vis, 
                foot_angle, 
                knee_angle, 
                used_extrapolated,
                landmarks=landmarks,
                person_height_px=person_height_px,
                camera_angle=cam_angle
            )
            
            feet_data[side] = {
                "side": prefix,
                "classification": foot_class["classification"],
                "confidence": foot_class["confidence"],
                "visibility": vis,
                "contact": foot_contact,
                "keypoints": {"heel": heel, "toe": toe, "ankle": ankle},
                "fallback_used": foot_class["fallback_used"],
                "reasoning": foot_class["reasoning"]
            }
            
        # Aggregate
        agg = aggregate_person_classification(feet_data["left"], feet_data["right"])
        
        final_conf, notes = compute_confidence_score(
            visibility_score=(feet_data["left"]["visibility"]["composite_score"] + feet_data["right"]["visibility"]["composite_score"])/2,
            person_detection_conf=p["confidence"],
            floor_estimation_conf=floor_est["confidence"],
            image_quality=quality,
            used_fallback=feet_data["left"]["fallback_used"] or feet_data["right"]["fallback_used"],
            is_extrapolated=any([k.get("extrapolated", False) for f in feet_data.values() for k in f["keypoints"].values() if k])
        )
        
        persons_result.append({
            "person_id": idx + 1,
            "bounding_box": p["bbox"],
            "detection_confidence": round(p["confidence"], 3),
            "pose_detected": True,
            "classification": {
                "label": agg["classification"],
                "confidence": final_conf,
                "reasoning": notes + [agg["reasoning"]]
            },
            "feet": feet_data,
            "floor_estimation": floor_est,
            "knee_angles": {
                "left_knee_angle_deg": compute_knee_angle(landmarks.get("LEFT_HIP"), landmarks.get("LEFT_KNEE"), landmarks.get("LEFT_ANKLE")),
                "right_knee_angle_deg": compute_knee_angle(landmarks.get("RIGHT_HIP"), landmarks.get("RIGHT_KNEE"), landmarks.get("RIGHT_ANKLE"))
            }
        })

    processing_time = int((time.time() - start_time) * 1000)
    
    result = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "processing_time_ms": processing_time,
        "image_metadata": {
            "original_width": metadata["original_size"][0],
            "original_height": metadata["original_size"][1],
            "quality_score": quality
        },
        "persons": persons_result,
        "warnings": [],
        "errors": []
    }
    
    if options.get("return_annotated_image", True):
        ann = annotate_image(img, result)
        result["annotated_image_base64"] = image_to_base64(ann)
        
    return result
