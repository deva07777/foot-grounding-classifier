# Technical Notes

## SECTION 1 - Assumptions Made
- Image must be side-profile angle for accurate geometric analysis.
- Person must be seated.
- Feet must be visible below clothing.
- Floor is flat and horizontal.
- Single primary subject per image (though multiple are handled, primary is prioritized).
- Minimum image resolution of 320px height for reliable keypoint extraction.
- Standard camera FOV (no excessive fisheye distortion).

## SECTION 2 - Known Limitations
- **Long/baggy clothing hides feet:** 
  Returns Unknown classification with 
  message: 'Feet not visible — long 
  clothing occlusion detected. Unable 
  to classify foot grounding. Recommend: 
  image from angle showing feet below 
  clothing hemline.' System will not 
  attempt keypoint extrapolation in 
  this scenario.
- **Front-facing camera:** Severely reduces accuracy and geometry interpretation.
- **Thick-soled shoes:** Can affect dorsiflexion angle readings by 10-20 degrees due to ankle elevation relative to the floor.
- **Chair wheels/base:** In certain perspectives, chair components can occasionally interfere with floor plane estimation.
- **Rear foot occlusion:** Often partially occluded in strict side-profile images.
- **Low contrast floors:** Carpets or dark floors blending with shoes can reduce floor estimation confidence.
- **System optimized for side-profile only:** Generalization to oblique angles may require confidence penalties.

## SECTION 3 - Future Improvements
- **Video/multi-frame temporal analysis:** For temporal smoothing and jitter reduction.
- **Full ergonomic scoring system:** Expanding scope to include back angle, monitor height, and knee angle.
- **3D pose estimation:** Implementing true depth analysis for perspective correction.
- **Depth camera integration:** Leveraging hardware like Intel RealSense for ground truth distance.
- **Clothing detection:** Explicit segmentation models to handle long dresses and bagginess.
- **Batch processing:** Support for analyzing an entire office asynchronously.
- **PDF ergonomic report generation:** Automated summaries for HR or health departments.
- **Mobile app:** Easy capture and instantaneous feedback for end users.
- **Learning-based classifier:** Transitioning to a neural classifier after collecting 5000+ labeled images.
- **Department-level analytics dashboard:** Aggregated insights on office ergonomic health.
