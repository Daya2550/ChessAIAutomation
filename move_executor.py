"""Move coordinate conversion, browser execution, and post-move visual verification."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import chess

from board_detector import BoardDetector, BoardRegion
from browser_controller import BrowserBackend
from fen_generator import board_matrix_to_placement
from move_validator import infer_move_from_placement, verify_move_applied
from piece_recognition import PieceRecognizer


@dataclass
class ExecutionResult:
    """Outcome of executing and visually verifying a chess move."""

    verified: bool
    observed_placement: Optional[str]
    attempts: int
    message: str
    opponent_reply: Optional[chess.Move] = None


class MoveExecutor:
    """Executes legal chess moves in the browser and verifies visual state."""

    def __init__(
        self,
        browser: BrowserBackend,
        detector: BoardDetector,
        recognizer: PieceRecognizer,
        animation_delay: float = 0.35,
        max_retries: int = 2,
        interaction_mode: str = "click",
    ) -> None:
        self.browser = browser
        self.detector = detector
        self.recognizer = recognizer
        self.animation_delay = animation_delay
        self.max_retries = max_retries
        self.interaction_mode = interaction_mode

    def execute_and_verify(
        self,
        move: chess.Move,
        expected_board: chess.Board,
        region: BoardRegion,
        orientation: str,
    ) -> ExecutionResult:
        """Perform the mouse interaction for `move` and verify the resulting board."""
        from_sq = chess.square_name(move.from_square)
        to_sq = chess.square_name(move.to_square)
        fx, fy = region.chess_square_center(from_sq, orientation=orientation)
        tx, ty = region.chess_square_center(to_sq, orientation=orientation)

        last_placement: Optional[str] = None
        attempts = 0

        for attempt in range(1, self.max_retries + 2):
            attempts = attempt
            use_drag = (
                self.interaction_mode == "drag"
                if attempt == 1
                else (self.interaction_mode != "drag" if attempt % 2 == 0 else self.interaction_mode == "drag")
            )
            if use_drag:
                self.browser.drag(fx, fy, tx, ty)
            else:
                self.browser.click(fx, fy)
                time.sleep(0.10)
                self.browser.click(tx, ty)

            if move.promotion is not None:
                time.sleep(0.15)
                self._handle_promotion_dialog(move.promotion, region, tx, ty)

            time.sleep(self.animation_delay)
            screenshot = self.browser.capture_screenshot()
            squares = self.detector.extract_squares(screenshot, region)
            rec = self.recognizer.recognize_board(squares)
            last_placement = board_matrix_to_placement(rec.matrix, orientation=orientation)

            if verify_move_applied(expected_board, last_placement):
                return ExecutionResult(
                    verified=True,
                    observed_placement=last_placement,
                    attempts=attempts,
                    message=f"Move {move.uci()} verified on attempt {attempt}.",
                )

            # Handle fast-replying opponents (e.g., bots that move within animation_delay)
            fast_reply = infer_move_from_placement(expected_board, last_placement)
            if fast_reply is not None:
                return ExecutionResult(
                    verified=True,
                    observed_placement=last_placement,
                    attempts=attempts,
                    message=f"Move {move.uci()} verified (with fast reply {fast_reply.uci()}).",
                    opponent_reply=fast_reply,
                )

        return ExecutionResult(
            verified=False,
            observed_placement=last_placement,
            attempts=attempts,
            message=(
                f"Move {move.uci()} failed verification after {attempts} attempt(s). "
                f"Expected {expected_board.board_fen()}, observed {last_placement}."
            ),
        )

    def _handle_promotion_dialog(
        self,
        promo_piece: chess.PieceType,
        region: BoardRegion,
        tx: int,
        ty: int,
    ) -> None:
        """Click the requested promotion piece in local testboard or Chess.com UI."""
        symbol = chess.piece_symbol(promo_piece).lower()
        # Local testboard selector
        if self.browser.click_selector(f'.promo-btn[data-promo="{symbol}"]'):
            return
        # Chess.com promotion piece selector fallback
        if self.browser.click_selector(f'[class*="promotion-piece"][class*="{symbol}"]'):
            return

        # Geometric fallback: Chess.com shows Q, N, R, B stacked vertically from target square
        order = {chess.QUEEN: 0, chess.KNIGHT: 1, chess.ROOK: 2, chess.BISHOP: 3}
        offset_idx = order.get(promo_piece, 0)
        sq_h = region.square_height
        direction = 1 if ty < region.y + region.height / 2 else -1
        self.browser.click(tx, int(round(ty + direction * offset_idx * sq_h)))
