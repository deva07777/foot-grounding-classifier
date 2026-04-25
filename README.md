# Foot Grounding Classification System

## Project Overview
The Foot Grounding Classification System is a computer vision pipeline designed to analyze side-profile images of seated individuals and classify their foot grounding state (Fully Grounded, Partially Grounded, Not Grounded, or Unknown). It provides automated ergonomic assessment via a robust API and an interactive Streamlit frontend.

## System Architecture Summary
- **Backend**: FastAPI-based REST API handling image processing and classification.
- **Pipeline**:
  - **Person Detection**: YOLOv8 with IOU filtering for robust subject localization.
  - **Pose Estimation**: MediaPipe for high-fidelity skeletal keypoint extraction (heel, toe, ankle, knee).
  - **Geometric Analysis**: Rule-based reasoning engine utilizing floor estimation and joint angles.
- **Frontend**: Streamlit web application for image uploading, visualization, and result rendering.

## Installation Steps

### Option 1: Python Virtual Environment
1. Clone the repository and navigate to the root directory.
2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
3. Install dependencies for backend and frontend:
   ```bash
   pip install -r backend/requirements.txt
   pip install -r frontend/requirements.txt
   ```

### Option 2: Docker
1. Build the Docker containers using Docker Compose:
   ```bash
   docker-compose build
   ```
2. Start the services:
   ```bash
   docker-compose up -d
   ```

## Running the Application Locally
**Backend**:
```bash
cd backend
uvicorn app.main:app --reload --port 8000
```
**Frontend**:
```bash
cd frontend/src
streamlit run app.py
```

## Accessing the Application
- Backend API:  http://localhost:8000
- API Docs:     http://localhost:8000/docs
- Frontend UI:  http://localhost:8501

## API Endpoints Documentation

### `GET /health`
Returns the health status of the API.

### `POST /upload`
Accepts an image upload and triggers the classification pipeline.
- **Request**: `multipart/form-data` with `file` key.
- **Response**: JSON containing the classification results.

### POST /predict
Accepts a previously uploaded image via 
image_id returned from /upload endpoint 
and runs the full foot grounding 
classification pipeline on it.
- Request: JSON body with image_id field
- Response: Full classification JSON 
  including per-foot results, confidence 
  scores, reasoning notes, and 
  base64 annotated image

## Request/Response Example
**Request:**
```bash
curl -X POST "http://localhost:8000/upload" -H "accept: application/json" -H "Content-Type: multipart/form-data" -F "file=@sample.jpg"
```
**Response:**
```json
{
  "timestamp": "2026-04-25T20:00:00Z",
  "persons": [
    {
      "person_id": 1,
      "classification": {
        "label": "Fully Grounded",
        "confidence": 0.85,
        "reasoning": "High confidence classification. L: Fully Grounded | R: Fully Grounded"
      }
    }
  ]
}
```

## Dependencies
### Backend
- FastAPI 0.110+
- Uvicorn 0.29+
- OpenCV 4.9+
- MediaPipe 0.10+
- Ultralytics 8.0+ (YOLOv8)
- NumPy 1.26+
- Pillow 10.0+
- python-multipart 0.0.9+

### Frontend
- Streamlit 1.32+
- Requests 2.31+
- Pillow 10.0+
