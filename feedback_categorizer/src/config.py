"""
Configuration management for the feedback categorization service.
"""
from pydantic_settings import BaseSettings
from typing import Optional
import os


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # LLM Provider Configuration
    llm_provider: str = "openai"  # Options: openai, anthropic, yandexgpt
    
    # OpenAI Configuration
    openai_api_key: Optional[str] = None
    openai_model: str = "gpt-4o-mini"
    
    # Anthropic Configuration
    anthropic_api_key: Optional[str] = None
    anthropic_model: str = "claude-3-5-sonnet-20241022"
    
    # YandexGPT Configuration
    yc_cloud_id: Optional[str] = None
    yc_folder_id: Optional[str] = None
    yc_service_account_json_path: Optional[str] = None
    yandexgpt_model: str = "lite://default"
    
    # Application Settings
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    log_level: str = "INFO"
    
    # Database (optional)
    database_url: Optional[str] = "sqlite+aiosqlite:///./feedback_categorizer.db"
    
    # ML Settings
    ml_model_path: Optional[str] = "./ml_models"
    min_samples_for_ml: int = 10  # Minimum samples needed to train ML model
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False
        
        @classmethod
        def parse_env_var(cls, field_name: str, raw_val: str):
            """Custom parser for environment variables."""
            if field_name == "llm_provider":
                return raw_val.lower()
            return raw_val
    
    def validate_llm_config(self) -> bool:
        """Validate that the selected LLM provider has required credentials."""
        if self.llm_provider == "openai":
            return bool(self.openai_api_key)
        elif self.llm_provider == "anthropic":
            return bool(self.anthropic_api_key)
        elif self.llm_provider == "yandexgpt":
            return bool(self.yc_cloud_id and self.yc_folder_id)
        return False
    
    def get_llm_model(self) -> str:
        """Get the model name for the selected LLM provider."""
        if self.llm_provider == "openai":
            return self.openai_model
        elif self.llm_provider == "anthropic":
            return self.anthropic_model
        elif self.llm_provider == "yandexgpt":
            return self.yandexgpt_model
        raise ValueError(f"Unknown LLM provider: {self.llm_provider}")


# Global settings instance
settings = Settings()
