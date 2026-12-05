from functools import lru_cache
from pathlib import Path

from pydantic import Field, FilePath
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Settings shared by every command. Values come from defaults, then .env / READER_* variables."""
    model_config = SettingsConfigDict(env_file=".env", env_prefix="READER_", extra="ignore")

    det_model: FilePath = Field(description="SCRFD face detector (.onnx or .xml)")
    embed_model: FilePath = Field(description="recognition model that builds the index (register)")
    query_embed_model: FilePath | None = Field(None, description="sketch embedder used to search (recognize)")
    device: str = Field("CPU", description="OpenVINO device")
    cache_dir: Path = Path("./ov_cache")
    det_width: int = Field(640, gt=0)
    det_height: int = Field(640, gt=0)
    det_thresh: float = Field(0.5, ge=0.0, le=1.0, description="detector score threshold")
    face_size: int = Field(112, gt=0, multiple_of=112, description="aligned crop size")
    index_dir: Path = Path("./gallery")
    match_threshold: float = Field(0.4, ge=0.0, le=1.0, description="min cosine similarity for a match")
    top_k: int = Field(1, ge=1, description="index hits shown per face")

    @property
    def det_size(self) -> tuple[int, int]:
        return (self.det_width, self.det_height)


@lru_cache
def get_settings() -> Settings:
    return Settings()


def load_settings(overrides: dict | None = None) -> Settings:
    """Build Settings from .env, with any non-None overrides (the CLI flags) applied on top."""
    overrides = {k: v for k, v in (overrides or {}).items() if v is not None and k in Settings.model_fields}
    return Settings(**overrides)
