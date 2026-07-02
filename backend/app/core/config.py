from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    anthropic_api_key: str
    database_url: str

    storage_backend: str = "local"
    storage_local_path: str = "./uploads"

    file_retention_days: int = 30

    llm_model: str = "claude-sonnet-4-6"
    llm_max_retries: int = 3
    llm_timeout: float = 60.0

    embedding_model: str = "all-MiniLM-L6-v2"
    skill_match_threshold: float = 0.75
    skill_match_llm_threshold: float = 0.65

    frequent_switcher_threshold_years: float = 1.5
    min_roles_for_tenure_calc: int = 2

    score_strong_threshold: int = 75
    score_moderate_threshold: int = 50


settings = Settings()
