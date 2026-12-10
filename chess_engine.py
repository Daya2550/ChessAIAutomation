"""Stockfish UCI chess engine integration using python-chess."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import chess
import chess.engine

from config import EngineConfig, find_stockfish_binary


@dataclass
class EngineResult:
    """Result of a Stockfish best-move calculation."""

    best_move: Optional[chess.Move]
    eval_text: str
    score_cp: Optional[int]
    mate_in: Optional[int]
    depth: int
    pv: List[chess.Move]


class ChessEngine:
    """Manages a Stockfish UCI engine process with configurable difficulty and time."""

    def __init__(self, config: Optional[EngineConfig] = None) -> None:
        self.config = config or EngineConfig()
        self._engine: Optional[chess.engine.SimpleEngine] = None

    @property
    def is_running(self) -> bool:
        return self._engine is not None

    def start(self) -> None:
        """Start the Stockfish UCI process and apply configuration."""
        if self._engine is not None:
            return
        binary = self.config.stockfish_path or find_stockfish_binary()
        if not binary:
            raise FileNotFoundError(
                "Stockfish executable not found. Install Stockfish or set STOCKFISH_PATH."
            )
        self.config.stockfish_path = binary
        self._engine = chess.engine.SimpleEngine.popen_uci(binary)
        self.configure(
            skill_level=self.config.skill_level,
            threads=self.config.threads,
            hash_mb=self.config.hash_mb,
        )

    def stop(self) -> None:
        """Cleanly shut down the Stockfish process."""
        if self._engine is not None:
            try:
                self._engine.quit()
            except Exception:
                pass
            finally:
                self._engine = None

    def configure(
        self,
        skill_level: Optional[int] = None,
        threads: Optional[int] = None,
        hash_mb: Optional[int] = None,
    ) -> None:
        """Update Stockfish UCI options."""
        if skill_level is not None:
            self.config.skill_level = max(0, min(20, int(skill_level)))
        if threads is not None:
            self.config.threads = max(1, int(threads))
        if hash_mb is not None:
            self.config.hash_mb = max(16, int(hash_mb))

        if self._engine is not None:
            options = {
                "Skill Level": self.config.skill_level,
                "Threads": self.config.threads,
                "Hash": self.config.hash_mb,
            }
            supported = {k: v for k, v in options.items() if k in self._engine.options}
            if supported:
                self._engine.configure(supported)

    def set_thinking_time(self, seconds: float) -> None:
        """Set thinking time per move in seconds."""
        self.config.thinking_time = max(0.05, float(seconds))

    def analyze_best_move(
        self,
        board: chess.Board,
        thinking_time: Optional[float] = None,
    ) -> EngineResult:
        """Calculate the best legal move and evaluation for the given board."""
        if self._engine is None:
            self.start()
        assert self._engine is not None

        if board.is_game_over():
            return EngineResult(
                best_move=None,
                eval_text="Game Over",
                score_cp=None,
                mate_in=None,
                depth=0,
                pv=[],
            )

        limit = chess.engine.Limit(time=thinking_time or self.config.thinking_time)
        info = self._engine.analyse(board, limit)
        pv = info.get("pv", [])
        best_move = pv[0] if pv else None
        if best_move is None:
            play_result = self._engine.play(board, limit)
            best_move = play_result.move

        score_cp: Optional[int] = None
        mate_in: Optional[int] = None
        eval_text = "0.00"

        pov_score = info.get("score")
        if pov_score is not None:
            white_score = pov_score.white()
            if white_score.is_mate():
                mate_in = white_score.mate()
                eval_text = f"M{mate_in}" if mate_in and mate_in > 0 else f"#-{abs(mate_in or 0)}"
            else:
                score_cp = white_score.score()
                if score_cp is not None:
                    eval_text = f"{score_cp / 100.0:+.2f}"

        return EngineResult(
            best_move=best_move,
            eval_text=eval_text,
            score_cp=score_cp,
            mate_in=mate_in,
            depth=int(info.get("depth", 0)),
            pv=list(pv),
        )
