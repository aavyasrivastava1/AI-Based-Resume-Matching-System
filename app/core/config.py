from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "AI Resume Matching System"
    debug: bool = False
    host: str = "0.0.0.0"
    port: int = 8000

    embedding_model: str = "all-MiniLM-L6-v2"
    top_k: int = 5

    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"

    data_dir: str = "data"
    index_dir: str = "data/index"


settings = Settings()
