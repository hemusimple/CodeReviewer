"""config.py – centralised settings loaded from .env or CI environment variables"""

from functools import lru_cache
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Platform
    platform: str = "github"               # "gitlab" | "github"

    # GitLab
    gitlab_url: str = "https://gitlab.com"
    gitlab_token: str = ""

    # GitHub — reads from REVIEWER_TOKEN env var (GitHub blocks "GITHUB_" prefix)
    github_token: str = Field(default="", validation_alias="REVIEWER_TOKEN")

    # Ollama
    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "mistral"

    # Webhook (only used in server mode)
    webhook_secret: str = ""

    # Agent behaviour
    max_files_per_mr: int = 20
    max_diff_lines: int = 500
    review_extensions: str = ".kt,.kts"
    post_summary: bool = True

    # CI mode
    ci_mode: bool = False

    # Optional: write review output to a file (useful for CI artifacts)
    log_file: str = "review_output.log"

    @property
    def allowed_extensions(self) -> list[str]:
        return [e.strip() for e in self.review_extensions.split(",")]


@lru_cache
def get_settings() -> Settings:
    return Settings()
