"""Autonomous AI Chess Game Manager orchestrating the full observe-think-act-verify loop."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import chess

from board_detector import BoardDetector, BoardRegion
from browser_controller import BrowserBackend, BrowserDisconnectedError
from chess_engine import ChessEngine
from config import AutomationConfig
from fen_generator import board_matrix_to_placement
from move_executor import MoveExecutor
from move_validator import (
    get_game_outcome,
    infer_move_from_placement,
    validate_placement,
)
from piece_recognition import PieceRecognizer


@dataclass
class GameSnapshot:
    """Thread-safe snapshot of the current AI and game state for the dashboard."""

    ai_status: str = "Idle"
    browser_status: str = "Disconnected"
    playing_as: str = "White"
    current_turn: str = "White"
    best_move: str = "-"
    eval_score: str = "0.00"
    current_fen: str = chess.STARTING_FEN
    move_history: List[str] = field(default_factory=list)
    last_error: str = ""
    game_over_reason: str = ""
    difficulty: int = 10
    thinking_time: float = 0.5


class GameManager:
    """Coordinates browser observation, board recognition, Stockfish, and move verification."""

    def __init__(
        self,
        browser: BrowserBackend,
        engine: ChessEngine,
        detector: Optional[BoardDetector] = None,
        recognizer: Optional[PieceRecognizer] = None,
        config: Optional[AutomationConfig] = None,
        on_update: Optional[Callable[[GameSnapshot], None]] = None,
    ) -> None:
        self.browser = browser
        self.engine = engine
        self.detector = detector or BoardDetector()
        self.recognizer = recognizer or PieceRecognizer()
        self.config = config or AutomationConfig()
        self.on_update = on_update

        self.executor = MoveExecutor(
            browser=self.browser,
            detector=self.detector,
            recognizer=self.recognizer,
            animation_delay=self.config.animation_delay,
            max_retries=self.config.max_move_retries,
            interaction_mode=self.config.interaction_mode,
        )

        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._pause_event.set()  # set = not paused

        self.board = chess.Board()
        self.orientation: str = "white"
        self.playing_color: Optional[chess.Color] = chess.WHITE
        self.board_region: Optional[BoardRegion] = None
        self._move_san_history: List[str] = []
        self._calibrated_this_session = False

        self._snapshot = GameSnapshot(
            difficulty=self.engine.config.skill_level,
            thinking_time=self.engine.config.thinking_time,
        )

    def get_snapshot(self) -> GameSnapshot:
        with self._lock:
            return GameSnapshot(
                ai_status=self._snapshot.ai_status,
                browser_status=self._snapshot.browser_status,
                playing_as=self._snapshot.playing_as,
                current_turn=self._snapshot.current_turn,
                best_move=self._snapshot.best_move,
                eval_score=self._snapshot.eval_score,
                current_fen=self._snapshot.current_fen,
                move_history=list(self._snapshot.move_history),
                last_error=self._snapshot.last_error,
                game_over_reason=self._snapshot.game_over_reason,
                difficulty=self._snapshot.difficulty,
                thinking_time=self._snapshot.thinking_time,
            )

    def _update_snapshot(self, **kwargs) -> None:
        with self._lock:
            for k, v in kwargs.items():
                setattr(self._snapshot, k, v)
            snap = GameSnapshot(
                ai_status=self._snapshot.ai_status,
                browser_status=self._snapshot.browser_status,
                playing_as=self._snapshot.playing_as,
                current_turn=self._snapshot.current_turn,
                best_move=self._snapshot.best_move,
                eval_score=self._snapshot.eval_score,
                current_fen=self._snapshot.current_fen,
                move_history=list(self._snapshot.move_history),
                last_error=self._snapshot.last_error,
                game_over_reason=self._snapshot.game_over_reason,
                difficulty=self._snapshot.difficulty,
                thinking_time=self._snapshot.thinking_time,
            )
        if self.on_update is not None:
            self.on_update(snap)

    def set_playing_as(self, color: str) -> None:
        c = color.lower()
        if c == "black":
            self.playing_color = chess.BLACK
            self.orientation = "black"
            self._update_snapshot(playing_as="Black")
        else:
            self.playing_color = chess.WHITE
            self.orientation = "white"
            self._update_snapshot(playing_as="White")

    def set_difficulty(self, skill_level: int) -> None:
        self.engine.configure(skill_level=skill_level)
        self._update_snapshot(difficulty=self.engine.config.skill_level)

    def set_thinking_time(self, seconds: float) -> None:
        self.engine.set_thinking_time(seconds)
        self._update_snapshot(thinking_time=self.engine.config.thinking_time)

    def start(self, navigate_url: Optional[str] = None) -> None:
        """Start the autonomous loop in a background thread."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._pause_event.set()
        self._thread = threading.Thread(
            target=self._run_loop, args=(navigate_url,), daemon=True
        )
        self._thread.start()

    def pause(self) -> None:
        self._pause_event.clear()
        self._update_snapshot(ai_status="Paused")

    def resume(self) -> None:
        self._pause_event.set()
        self._update_snapshot(ai_status="Resuming")

    def stop(self) -> None:
        self._stop_event.set()
        self._pause_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self.engine.stop()
        self._update_snapshot(ai_status="Stopped")

    def restart(self, initial_fen: Optional[str] = None) -> None:
        """Reset internal chess state and re-synchronize with the visible board."""
        self.board = chess.Board(initial_fen) if initial_fen else chess.Board()
        self._move_san_history.clear()
        self.board_region = None
        self._update_snapshot(
            current_fen=self.board.fen(),
            current_turn="White" if self.board.turn == chess.WHITE else "Black",
            move_history=[],
            best_move="-",
            eval_score="0.00",
            game_over_reason="",
            last_error="",
            ai_status="Restarted",
        )

    def _run_loop(self, navigate_url: Optional[str]) -> None:
        try:
            self._update_snapshot(ai_status="Connecting", browser_status="Connecting", last_error="")
            if not self.browser.is_connected():
                self.browser.connect()
            if navigate_url:
                self.browser.navigate(navigate_url)
            self._update_snapshot(browser_status="Connected", ai_status="Starting Engine")
            self.engine.start()
            self._update_snapshot(ai_status="Waiting for Game")

            while not self._stop_event.is_set():
                self._pause_event.wait(timeout=0.2)
                if self._stop_event.is_set():
                    break
                if not self._pause_event.is_set():
                    continue

                if not self.browser.is_connected():
                    raise BrowserDisconnectedError("Browser connection lost.")

                self.step_once()
                time.sleep(self.config.poll_interval)

        except BrowserDisconnectedError as exc:
            self._update_snapshot(
                browser_status="Disconnected",
                ai_status="Disconnected",
                last_error=str(exc),
            )
        except Exception as exc:
            self._update_snapshot(
                ai_status="Error",
                last_error=str(exc),
            )

    def step_once(self) -> bool:
        """Execute a single observe -> validate -> think -> act -> verify cycle.

        Returns True if the game is still active, False if game over.
        """
        if not self.browser.is_connected():
            raise BrowserDisconnectedError("Browser is not connected.")

        self._update_snapshot(ai_status="Observing Board", browser_status="Connected")
        screenshot = self.browser.capture_screenshot()
        region = self.detector.detect_board(screenshot, hint=self.board_region)
        if region is None:
            self._update_snapshot(ai_status="Waiting for Board")
            return True
        self.board_region = region

        squares = self.detector.extract_squares(screenshot, region)

        # Auto-detect orientation & calibrate on starting position once per session
        if not self._calibrated_this_session:
            start_orient = self.recognizer.detect_starting_orientation(squares)
            if start_orient is not None:
                self.recognizer.calibrate_from_starting_board(squares, orientation=start_orient)
                self._calibrated_this_session = True

        rec = self.recognizer.recognize_board(squares)

        if rec.min_confidence < self.config.min_recognition_confidence and self.recognizer.is_calibrated:
            self._update_snapshot(
                ai_status="Recovering (Low Recognition Confidence)",
                last_error=f"Low square confidence: {rec.min_confidence:.2f}",
            )
            return True

        observed_placement = board_matrix_to_placement(rec.matrix, orientation=self.orientation)
        ok, msg = validate_placement(observed_placement)
        if not ok:
            self.board_region = None  # Re-detect board on next cycle in case page scrolled/resized
            self._update_snapshot(
                ai_status="Recovering (Invalid Board Read)",
                last_error=msg,
            )
            return True

        # Check if board was reset to starting position externally
        if (
            observed_placement == chess.STARTING_BOARD_FEN
            and self.board.board_fen() != chess.STARTING_BOARD_FEN
            and len(self.board.move_stack) > 0
        ):
            self.restart()

        # Sync opponent's move if board changed
        if observed_placement != self.board.board_fen():
            inferred = infer_move_from_placement(self.board, observed_placement)
            if inferred is None:
                # If we haven't recorded any moves yet, allow joining an in-progress mid-game board
                if len(self.board.move_stack) == 0:
                    turn_char = "w" if self.playing_color == chess.WHITE else "b"
                    candidate_fen = f"{observed_placement} {turn_char} KQkq - 0 1"
                    try:
                        synced = chess.Board(candidate_fen)
                        if synced.is_valid():
                            self.board = synced
                    except ValueError:
                        pass
                if observed_placement != self.board.board_fen():
                    self._update_snapshot(
                        ai_status="Recovering (Unrecognized Transition)",
                        last_error=(
                            f"Could not map visual change to a legal move from {self.board.board_fen()}"
                        ),
                    )
                    return True
            else:
                san = self.board.san(inferred)
                self.board.push(inferred)
                self._record_move(san)

        outcome = get_game_outcome(self.board)
        if outcome is not None:
            self._update_snapshot(
                ai_status="Game Over",
                game_over_reason=f"{outcome.reason} ({outcome.result_str})",
                current_fen=self.board.fen(),
            )
            return False

        # Wait if it is the opponent's turn
        if self.board.turn != self.playing_color:
            self._update_snapshot(
                ai_status="Waiting for Opponent",
                current_turn="White" if self.board.turn == chess.WHITE else "Black",
                current_fen=self.board.fen(),
            )
            return True

        # Calculate best move using Stockfish
        self._update_snapshot(
            ai_status="Thinking (Stockfish)",
            current_turn="White" if self.board.turn == chess.WHITE else "Black",
            current_fen=self.board.fen(),
        )
        result = self.engine.analyze_best_move(self.board)
        if result.best_move is None:
            self._update_snapshot(ai_status="Game Over")
            return False

        san = self.board.san(result.best_move)
        expected_board = self.board.copy(stack=False)
        expected_board.push(result.best_move)

        self._update_snapshot(
            ai_status=f"Executing {san}",
            best_move=f"{san} ({result.best_move.uci()})",
            eval_score=result.eval_text,
        )

        exec_res = self.executor.execute_and_verify(
            move=result.best_move,
            expected_board=expected_board,
            region=region,
            orientation=self.orientation,
        )
        if not exec_res.verified:
            self._update_snapshot(
                ai_status="Recovering (Move Verification Failed)",
                last_error=exec_res.message,
            )
            return True

        self.board.push(result.best_move)
        self._record_move(san)

        if exec_res.opponent_reply is not None:
            reply_san = self.board.san(exec_res.opponent_reply)
            self.board.push(exec_res.opponent_reply)
            self._record_move(reply_san)

        outcome = get_game_outcome(self.board)
        if outcome is not None:
            self._update_snapshot(
                ai_status="Game Over",
                game_over_reason=f"{outcome.reason} ({outcome.result_str})",
                current_fen=self.board.fen(),
            )
            return False

        self._update_snapshot(
            ai_status="Waiting for Opponent",
            current_turn="White" if self.board.turn == chess.WHITE else "Black",
            current_fen=self.board.fen(),
            last_error="",
        )
        return True

    def _record_move(self, san: str) -> None:
        ply = len(self.board.move_stack)
        move_num = (ply + 1) // 2
        if ply % 2 == 1:
            entry = f"{move_num}. {san}"
        else:
            entry = f"{move_num}... {san}"
        self._move_san_history.append(entry)
        self._update_snapshot(
            move_history=list(self._move_san_history),
            current_fen=self.board.fen(),
            current_turn="White" if self.board.turn == chess.WHITE else "Black",
        )
