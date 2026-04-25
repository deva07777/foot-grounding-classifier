# Evaluation Notes

## Classification Logic Summary
- **Fully Grounded**: Both heel and toe keypoints indicate "contact" based on floor proximity thresholds, and the dorsiflexion angle sits safely within the 55°–110° range.
- **Partially Grounded**: Only one foot keypoint (e.g., toe) makes contact, OR the foot is flat but structurally constrained by extreme dorsiflexion angles indicating non-optimal resting.
- **Not Grounded**: A strict hard rule dictates that if heel, midfoot, and toe are all strictly "none" regarding floor contact distance, it immediately classifies as Not Grounded.
- **Unknown**: Triggered by low visibility scores (e.g., max foot keypoint visibility < 0.25), typically indicating severe occlusion like long clothing or being entirely out of frame.
- **Person-Level Aggregation**: If both feet match, that classification is inherited. If mixed (e.g., Fully + Not Grounded), defaults to Partially Grounded. If one is Unknown, the known foot dictates the person's status with a minor confidence penalty.

## Key Technical Decisions
- **Why MediaPipe over COCO-only models:** MediaPipe's BlazePose natively outputs specific heel and foot index (toe) landmarks, which are crucial for fine-grained contact geometry, unlike COCO's single ankle point.
- **Why geometric reasoning over pure ML:** Rule-based geometric reasoning requires no training data, adapts instantly to new environments, and is 100% explainable for debugging edge cases.
- **Why dorsiflexion angle is used as cap:** It acts as an anatomical sanity check, preventing a foot that is physically resting on its toe (but appearing flat due to 2D projection) from being falsely labeled Fully Grounded.
- **Why IOU filtering for person detection:** Prevents ghost detections and duplicate poses caused by YOLO identifying background objects or clothing folds as secondary overlapping subjects.
- **Why floor_y from foot keypoints only:** Using bounding box bottoms often pulls the floor estimate down to the lowest pixel of a chair wheel, significantly distorting the distance calculations for the actual feet.

## Edge Case Handling Summary
- **One foot occluded**: System classifies based on the single visible foot with a 30% reduction in confidence.
- **Both feet occluded**: Returns an "Unknown" state safely rather than guessing.
- **Long clothing**: Bypasses dangerous keypoint extrapolation and returns "Unknown" with a specific actionable error message.
- **Multiple persons**: Bounding boxes are processed and classified entirely separately to prevent cross-contamination of landmarks.
- **Low contrast floor**: The floor estimator gracefully falls back to a heuristic flat plane using the lowest visible foot keypoints if line detection fails.
- **Camera angle variation**: Evaluates the aspect ratio and keypoint spread to detect non-side profiles, penalizing confidence or disabling geometry overrides entirely.
