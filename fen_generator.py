"""FEN generation and board-matrix conversion utilities."""

from __future__ import annotations

from typing import List, Optional

BoardMatrix = List[List[Optional[str]]]


def board_matrix_to_placement(matrix: BoardMatrix, orientation: str = "white") -> str:
    """Convert an 8x8 visual board matrix (row 0 = top) to FEN piece placement.

    When orientation is 'white', row 0 is rank 8 and col 0 is file 'a'.
    When orientation is 'black', row 0 is rank 1 and col 0 is file 'h'.
    """
    if len(matrix) != 8 or any(len(row) != 8 for row in matrix):
        raise ValueError("Board matrix must be 8x8.")

    rows = matrix if orientation == "white" else [list(reversed(r)) for r in reversed(matrix)]
    fen_ranks: List[str] = []
    for row in rows:
        empty_run = 0
        rank_str = []
        for cell in row:
            if cell is None or cell == "":
                empty_run += 1
            else:
                if empty_run > 0:
                    rank_str.append(str(empty_run))
                    empty_run = 0
                rank_str.append(cell)
        if empty_run > 0:
            rank_str.append(str(empty_run))
        fen_ranks.append("".join(rank_str))
    return "/".join(fen_ranks)


def placement_to_board_matrix(placement: str, orientation: str = "white") -> BoardMatrix:
    """Convert a FEN piece-placement string to an 8x8 visual matrix (row 0 = top)."""
    ranks = placement.split("/")
    if len(ranks) != 8:
        raise ValueError(f"Invalid FEN placement (expected 8 ranks): {placement}")

    matrix: BoardMatrix = []
    for rank_str in ranks:
        row: List[Optional[str]] = []
        for ch in rank_str:
            if ch.isdigit():
                row.extend([None] * int(ch))
            else:
                row.append(ch)
        if len(row) != 8:
            raise ValueError(f"Invalid rank width in FEN placement: {rank_str}")
        matrix.append(row)

    if orientation == "black":
        matrix = [list(reversed(r)) for r in reversed(matrix)]
    return matrix


def generate_fen(
    matrix: BoardMatrix,
    orientation: str = "white",
    turn: str = "w",
    castling: str = "KQkq",
    en_passant: str = "-",
    halfmove: int = 0,
    fullmove: int = 1,
) -> str:
    """Construct a full 6-field FEN string from an 8x8 visual board matrix."""
    placement = board_matrix_to_placement(matrix, orientation=orientation)
    castling_field = castling if castling else "-"
    ep_field = en_passant if en_passant else "-"
    return f"{placement} {turn} {castling_field} {ep_field} {halfmove} {fullmove}"
