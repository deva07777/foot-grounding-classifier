import os
import uuid
import shutil
from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel, Field
from typing import Optional

from app.core.config import settings
from app.pipeline.engine import run_pipeline, get_pose_estimator

app = FastAPI(
    title=settings.PROJECT_NAME,
    description="Classifies seated person foot grounding from side-profile images.",
    version=settings.VERSION
)

# Temporary storage for local development
UPLOAD_DIR = "/tmp/uploads" if os.name != 'nt' else os.path.join(os.environ.get('TEMP', 'C:\\temp'), 'uploads')
os.makedirs(UPLOAD_DIR, exist_ok=True)

class PredictOptions(BaseModel):
    run_segmentation: bool = Field(False, description="Enable foot segmentation")
    max_persons: int = Field(5, ge=1, le=10)
    primary_only: bool = False
    return_annotated_image: bool = True
    annotated_image_format: str = Field("base64", pattern="^(base64|url)$")
    floor_estimation_method: str = Field("auto", pattern="^(auto|heuristic|hough)$")

class PredictRequest(BaseModel):
    image_id: str
    options: Optional[PredictOptions] = PredictOptions()

@app.on_event("startup")
async def startup_event():
    # Preload models
    from app.pipeline.person_detector import YOLO
    _ = getattr(get_pose_estimator(), 'pose', None)
    _ = YOLO("yolov8n.pt") # Forces download/load

@app.get("/health", tags=["System"])
async def health():
    return {
        "status": "ok",
        "version": settings.VERSION,
        "models_loaded": {
            "person_detector": True,
            "pose_estimator": True,
            "foot_segmentor": False
        },
        "uptime_seconds": 0,
        "gpu_available": False
    }

@app.post("/upload", tags=["Upload"])
async def upload(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        return {"error": "Unsupported file format. Please upload an image."}
        
    image_id = str(uuid.uuid4())
    file_path = os.path.join(UPLOAD_DIR, image_id)
    
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    return {
        "image_id": image_id,
        "filename": file.filename,
        "size_bytes": file.size,
        "format": file.content_type
    }

@app.post("/predict", tags=["Inference"])
async def predict(request: PredictRequest):
    file_path = os.path.join(UPLOAD_DIR, request.image_id)
    if not os.path.exists(file_path):
        return {"error": "image_id not found or expired."}
        
    try:
        results = run_pipeline(file_path, request.options.model_dump())
        results["request_id"] = str(uuid.uuid4())
        results["image_id"] = request.image_id
        return results
    except Exception as e:
        return {"error": str(e)}
