from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    database_url: str
    gemini_api_key: str
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str = ""
    embedding_model_name: str = "all-MiniLM-L6-v2"
    environment: str = "development"

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


settings = Settings()
