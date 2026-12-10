"""Central configuration and Stockfish binary discovery for the Autonomous AI Chess Player."""

from __future__ import annotations

import os
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

if getattr(sys, "frozen", False):
    BUNDLE_ROOT = Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
    PROJECT_ROOT = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "AutonomousChessAI"
else:
    BUNDLE_ROOT = Path(__file__).resolve().parent
    PROJECT_ROOT = BUNDLE_ROOT

LOCAL_BOARD_DIR = BUNDLE_ROOT / "local_board"
BRIDGE_DIR = PROJECT_ROOT / "bridge"
CHROME_PROFILE_DIR = PROJECT_ROOT / ".chrome_profile"


def find_stockfish_binary() -> Optional[str]:
    """Locate the Stockfish UCI executable on the system."""
    env_path = os.environ.get("STOCKFISH_PATH")
    if env_path and Path(env_path).is_file():
        return env_path

    which_path = shutil.which("stockfish")
    if which_path:
        return which_path

    candidate_globs = [
        (BUNDLE_ROOT / "stockfish", "*.exe"),
        (PROJECT_ROOT / "stockfish", "*.exe"),
        (Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Packages", "*stockfish*.exe"),
        (Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Links", "*stockfish*.exe"),
        (Path("C:/Program Files/Stockfish"), "*.exe"),
        (Path("C:/tools"), "*stockfish*.exe"),
    ]
    for base_dir, pattern in candidate_globs:
        if base_dir.exists():
            for match in base_dir.rglob(pattern):
                if match.is_file():
                    return str(match)
    return None


@dataclass
class EngineConfig:
    """Configuration for the Stockfish UCI engine."""

    stockfish_path: Optional[str] = field(default_factory=find_stockfish_binary)
    skill_level: int = 10  # 0 (weakest) to 20 (strongest)
    thinking_time: float = 0.5  # seconds per move
    threads: int = 2
    hash_mb: int = 128


@dataclass
class AutomationConfig:
    """Configuration for the autonomous playing loop and browser interaction."""

    target_url: str = "https://www.chess.com/play"
    local_server_host: str = "127.0.0.1"
    local_server_port: int = 8765
    poll_interval: float = 0.35
    animation_delay: float = 0.50
    max_move_retries: int = 2
    interaction_mode: str = "click"  # "click" or "drag"
    min_recognition_confidence: float = 0.45

    @property
    def local_board_url(self) -> str:
        return f"http://{self.local_server_host}:{self.local_server_port}/index.html"
