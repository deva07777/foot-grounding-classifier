# Sample Outputs

This document illustrates the expected classification states, JSON output structures, and visual annotations produced by the Foot Grounding Classification System.

## 1. Fully Grounded
**Annotated Image Description:** Both feet are clearly flat on the floor. Bounding box encompasses the person, with keypoints showing the heel and toe interacting securely with the estimated floor line.

![Input Image](sample_outputs/fully_grounded/input.jpg)
![Annotated Output](sample_outputs/fully_grounded/annotated.png)

**JSON Output Example:**
```json
{
  "person_id": 1,
  "classification": {
    "label": "Fully Grounded",
    "confidence": 0.92,
    "reasoning": "High confidence classification. L: Fully Grounded | R: Fully Grounded"
  },
  "feet": {
    "left": {
      "side": "LEFT",
      "classification": "Fully Grounded",
      "confidence": 0.92,
      "contact": {
        "heel_contact": "contact",
        "midfoot_contact": "near",
        "toe_contact": "contact",
        "dorsiflexion_angle_deg": 85.5
      },
      "reasoning": "Heel: contact, Mid: near, Toe: contact. Eff Angle: 2.1°."
    },
    "right": {
      "side": "RIGHT",
      "classification": "Fully Grounded",
      "confidence": 0.92,
      "contact": {
        "heel_contact": "contact",
        "midfoot_contact": "near",
        "toe_contact": "contact",
        "dorsiflexion_angle_deg": 85.5
      },
      "reasoning": "Heel: contact, Mid: near, Toe: contact. Eff Angle: 2.1°."
    }
  }
}
```

## 2. Partially Grounded
**Annotated Image Description:** Only the toe (or heel) is touching the floor line, or the foot is at an angle. The visual overlay displays the floor line, but only the toe keypoint rests on it.

![Input Image](sample_outputs/partially_grounded/input.jpg)
![Annotated Output](sample_outputs/partially_grounded/annotated.png)

**JSON Output Example:**
```json
{
  "person_id": 1,
  "classification": {
    "label": "Partially Grounded",
    "confidence": 0.88,
    "reasoning": "Moderate confidence - visual verification recommended. L: Partially Grounded | R: Partially Grounded"
  },
  "feet": {
    "left": {
      "side": "LEFT",
      "classification": "Partially Grounded",
      "confidence": 0.88,
      "contact": {
        "heel_contact": "none",
        "midfoot_contact": "none",
        "toe_contact": "contact",
        "dorsiflexion_angle_deg": 68.5
      },
      "reasoning": "Heel: none, Mid: none, Toe: contact. Eff Angle: 28.5°. (Dorsiflexion angle 68.5° indicates non-flat foot posture)"
    },
    "right": {
      "side": "RIGHT",
      "classification": "Partially Grounded",
      "confidence": 0.88,
      "contact": {
        "heel_contact": "none",
        "midfoot_contact": "none",
        "toe_contact": "contact",
        "dorsiflexion_angle_deg": 68.5
      },
      "reasoning": "Heel: none, Mid: none, Toe: contact. Eff Angle: 28.5°. (Dorsiflexion angle 68.5° indicates non-flat foot posture)"
    }
  }
}
```

## 3. Not Grounded
**Annotated Image Description:** Both feet are suspended above the estimated floor line. Keypoints demonstrate a significant distance from the floor.

![Input Image](sample_outputs/not_grounded/input.jpg)
![Annotated Output](sample_outputs/not_grounded/annotated.png)

**JSON Output Example:**
```json
{
  "person_id": 1,
  "classification": {
    "label": "Not Grounded",
    "confidence": 0.95,
    "reasoning": "High confidence classification. L: Not Grounded | R: Not Grounded"
  },
  "feet": {
    "left": {
      "side": "LEFT",
      "classification": "Not Grounded",
      "confidence": 0.95,
      "contact": {
        "heel_contact": "none",
        "midfoot_contact": "none",
        "toe_contact": "none"
      },
      "reasoning": "Heel: none, Mid: none, Toe: none. [Hard rule: Not Grounded]"
    },
    "right": {
      "side": "RIGHT",
      "classification": "Not Grounded",
      "confidence": 0.95,
      "contact": {
        "heel_contact": "none",
        "midfoot_contact": "none",
        "toe_contact": "none"
      },
      "reasoning": "Heel: none, Mid: none, Toe: none. [Hard rule: Not Grounded]"
    }
  }
}
```

## 4. Unknown
**Annotated Image Description:** A bounding box is drawn around the person, but foot keypoints are absent due to heavy occlusion (e.g., long clothing or out of frame).

![Input Image](sample_outputs/unknown/input.jpg)
![Annotated Output](sample_outputs/unknown/annotated.png)

**JSON Output Example:**
```json
{
  "person_id": 1,
  "classification": {
    "label": "Unknown",
    "confidence": 0.20,
    "reasoning": "Low confidence - result may be unreliable."
  },
  "feet": {
    "left": {
      "classification": "Unknown",
      "confidence": 0.0,
      "reasoning": "Feet not visible — long clothing occlusion detected. Unable to classify foot grounding. Recommend: image from angle showing feet below clothing hemline."
    },
    "right": {
      "classification": "Unknown",
      "confidence": 0.0,
      "reasoning": "Feet not visible — long clothing occlusion detected. Unable to classify foot grounding. Recommend: image from angle showing feet below clothing hemline."
    }
  }
}
```
