import mediapipe as mp
import numpy as np

class PoseEstimator:
    def __init__(self, model_complexity: int = 1, min_confidence: float = 0.5):
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=True,
            model_complexity=model_complexity,       # 0=Lite, 1=Full, 2=Heavy
            smooth_landmarks=False,
            min_detection_confidence=min_confidence,
            min_tracking_confidence=min_confidence
        )
    
    def extract_keypoints(self, img_rgb: np.ndarray) -> dict:
        """
        Returns dict of landmark_name -> {x, y, z, visibility}
        Coordinates are normalized [0,1]; multiply by image dims for pixel coords if needed.
        In this pipeline, we will return pixel coordinates directly.
        """
        h, w = img_rgb.shape[:2]
        results = self.pose.process(img_rgb)
        
        if not results.pose_landmarks:
            return {"detected": False, "landmarks": {}}
        
        landmarks = {}
        for idx, lm in enumerate(results.pose_landmarks.landmark):
            name = self.mp_pose.PoseLandmark(idx).name
            landmarks[name] = {
                "x": lm.x * w,          # pixel x
                "y": lm.y * h,          # pixel y (0=top, increases downward)
                "z": lm.z,              # depth
                "visibility": lm.visibility,  # [0, 1]
                "extrapolated": False
            }
        
        return {
            "detected": True,
            "landmarks": landmarks,
        }
