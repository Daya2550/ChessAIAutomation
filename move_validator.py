"""Chess position validation, move inference, and game-state verification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import chess


VALID_PIECES = set("PNBRQKpnbrqk")


@dataclass
class GameOutcome:
    """Structured summary when a chess game reaches a terminal state."""

    reason: str
    winner: Optional[str]  # "white", "black", or None for draw
    result_str: str  # "1-0", "0-1", or "1/2-1/2"


def validate_placement(placement: str) -> Tuple[bool, str]:
    """Validate structural and chess-rule sanity of a FEN piece placement string."""
    ranks = placement.split("/")
    if len(ranks) != 8:
        return False, f"Expected 8 ranks, got {len(ranks)}"

    white_kings = 0
    black_kings = 0
    for rank_idx, rank_str in enumerate(ranks):
        file_count = 0
        for ch in rank_str:
            if ch.isdigit():
                val = int(ch)
                if val < 1 or val > 8:
                    return False, f"Invalid empty-square digit '{ch}'"
                file_count += val
            elif ch in VALID_PIECES:
                file_count += 1
                if ch == "K":
                    white_kings += 1
                elif ch == "k":
                    black_kings += 1
                if ch in ("P", "p") and rank_idx in (0, 7):
                    return False, f"Pawn on back rank ({rank_idx})"
            else:
                return False, f"Unexpected character '{ch}' in placement"
        if file_count != 8:
            return False, f"Rank {8 - rank_idx} has {file_count} squares instead of 8"

    if white_kings != 1 or black_kings != 1:
        return False, f"Invalid king count (K={white_kings}, k={black_kings})"

    return True, "OK"


def is_valid_fen(fen: str) -> Tuple[bool, str]:
    """Validate a complete FEN string using python-chess."""
    parts = fen.split()
    if not parts:
        return False, "Empty FEN"
    ok, msg = validate_placement(parts[0])
    if not ok:
        return False, msg
    try:
        board = chess.Board(fen)
        if not board.is_valid():
            return False, f"Illegal chess state: status={board.status()}"
    except ValueError as exc:
        return False, str(exc)
    return True, "OK"


def infer_move_from_placement(
    prev_board: chess.Board,
    observed_placement: str,
) -> Optional[chess.Move]:
    """Find the unique legal move from prev_board that produces observed_placement."""
    if prev_board.board_fen() == observed_placement:
        return None

    for move in prev_board.legal_moves:
        candidate = prev_board.copy(stack=False)
        candidate.push(move)
        if candidate.board_fen() == observed_placement:
            return move
    return None


def verify_move_applied(expected_board: chess.Board, observed_placement: str) -> bool:
    """Return True if the visually observed placement matches expected_board."""
    return expected_board.board_fen() == observed_placement


def is_legal_move(board: chess.Board, move: chess.Move) -> bool:
    """Return True if move is legal in the current board position."""
    return move in board.legal_moves


def get_game_outcome(board: chess.Board) -> Optional[GameOutcome]:
    """Return GameOutcome if the game is over, otherwise None."""
    outcome = board.outcome(claim_draw=True)
    if outcome is None:
        return None

    if outcome.winner is True:
        winner = "white"
    elif outcome.winner is False:
        winner = "black"
    else:
        winner = None

    reason_map = {
        chess.Termination.CHECKMATE: "Checkmate",
        chess.Termination.STALEMATE: "Stalemate",
        chess.Termination.INSUFFICIENT_MATERIAL: "Insufficient material",
        chess.Termination.SEVENTYFIVE_MOVES: "75-move rule",
        chess.Termination.FIVEFOLD_REPETITION: "Fivefold repetition",
        chess.Termination.FIFTY_MOVES: "50-move rule",
        chess.Termination.THREEFOLD_REPETITION: "Threefold repetition",
    }
    reason = reason_map.get(outcome.termination, str(outcome.termination))
    return GameOutcome(reason=reason, winner=winner, result_str=outcome.result())
