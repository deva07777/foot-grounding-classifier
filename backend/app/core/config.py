from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    PROJECT_NAME: str = "Foot Grounding Classification API"
    VERSION: str = "1.0.0"
    TARGET_SIZE: int = 640
    CONFIDENCE_THRESHOLD: float = 0.45

settings = Settings()
