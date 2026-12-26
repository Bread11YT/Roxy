"""Configuration and persistent settings management."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

if getattr(sys, "frozen", False):
    BASE_DIR = Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
    APP_DIR = Path(sys.executable).resolve().parent
else:
    BASE_DIR = Path(__file__).resolve().parent.parent
    APP_DIR = BASE_DIR

ASSETS_DIR = BASE_DIR / "assets"
LAYERS_DIR = ASSETS_DIR / "layers"
RIG_CONFIG_PATH = ASSETS_DIR / "rig.json"
_FBX_NEW_ANIME = ASSETS_DIR / "models" / "anime_girl_3d_model" / "tripo_convert_48a421d9-bdbf-4188-816a-b83a6b414f69.fbx"
_FBX_IN_ASSETS = ASSETS_DIR / "models" / "Roxy_Rigged2.fbx"
_FBX_IN_MODEL = BASE_DIR / "model-scrap-v2" / "Roxy_Rigged2.fbx"
MODEL_3D_PATH = (
    _FBX_NEW_ANIME
    if _FBX_NEW_ANIME.exists()
    else (_FBX_IN_MODEL if _FBX_IN_MODEL.exists() else _FBX_IN_ASSETS)
)
SETTINGS_PATH = APP_DIR / "settings.json"


@dataclass
class CompanionSettings:
    """User preferences persisted across restarts."""

    character_mode: str = "2d"  # "2d" | "3d"
    model_yaw_deg: float = -10.5
    scale: float = 0.0  # 0.0 means auto-pick based on screen height on first run
    pos_x: int | None = None
    pos_y: int | None = None
    always_on_top: bool = True
    click_through: bool = False
    lock_position: bool = False
    track_cursor: bool = True
    enable_bubbles: bool = True
    enable_idle_sleep: bool = True
    idle_sleep_seconds: int = 180
    enable_sounds: bool = True
    enable_music_reaction: bool = True
    music_style: str = "auto"  # "auto" | "nod" | "dance"
    music_sensitivity: float = 1.0
    forced_mood: str = "auto"
    notes: str = ""


def load_settings() -> CompanionSettings:
    """Load persisted settings or fall back to defaults."""
    if not SETTINGS_PATH.exists():
        return CompanionSettings()
    try:
        raw = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
        valid_fields = {f for f in CompanionSettings.__dataclass_fields__}
        filtered = {k: v for k, v in raw.items() if k in valid_fields}
        return CompanionSettings(**filtered)
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return CompanionSettings()


def save_settings(settings: CompanionSettings) -> None:
    """Persist settings safely to disk."""
    try:
        SETTINGS_PATH.write_text(
            json.dumps(asdict(settings), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except OSError:
        pass
