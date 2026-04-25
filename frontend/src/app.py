import streamlit as st
import requests
import os
from PIL import Image
import io
import base64

API_URL = os.environ.get("VITE_API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Foot Grounding Classifier", layout="wide")

st.title("🦶 Foot Grounding Classification")

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp"])

if uploaded_file is not None:
    # 1. Show preview
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Original Image")
        st.image(uploaded_file, use_container_width=True)
    
    if st.button("Analyze Foot Grounding", type="primary"):
        with st.spinner("Analyzing..."):
            # Upload to backend
            files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
            upload_res = requests.post(f"{API_URL}/upload", files=files)
            
            if upload_res.status_code == 200:
                image_id = upload_res.json()["image_id"]
                
                # Predict
                predict_payload = {
                    "image_id": image_id,
                    "options": {
                        "return_annotated_image": True,
                        "floor_estimation_method": "auto"
                    }
                }
                
                pred_res = requests.post(f"{API_URL}/predict", json=predict_payload)
                
                if pred_res.status_code == 200:
                    data = pred_res.json()
                    
                    with col2:
                        st.subheader("Annotated Result")
                        if "annotated_image_base64" in data:
                            # Extract base64 part
                            b64 = data["annotated_image_base64"].split(",")[1]
                            img_data = base64.b64decode(b64)
                            image = Image.open(io.BytesIO(img_data))
                            st.image(image, use_container_width=True)
                            
                    st.subheader("Classification Results")
                    if data.get("persons"):
                        for person in data["persons"]:
                            st.markdown(f"**Person {person['person_id']}**")
                            cls_data = person["classification"]
                            st.info(f"Class: **{cls_data['label']}** (Confidence: {cls_data['confidence']:.0%})")
                            st.write("Reasoning:")
                            for r in cls_data["reasoning"]:
                                st.write(f"- {r}")
                            
                            st.json(person["feet"])
                    else:
                        st.warning("No persons detected.")
                else:
                    st.error(f"Prediction failed: {pred_res.text}")
            else:
                st.error(f"Upload failed: {upload_res.text}")
