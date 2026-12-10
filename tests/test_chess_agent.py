"""Comprehensive test suite for the Autonomous AI Chess Player."""

from __future__ import annotations

import time

import chess
import numpy as np
import pytest
from PIL import Image, ImageDraw

from board_detector import BoardDetector, BoardRegion
from browser_controller import BrowserDisconnectedError, MockBrowserBackend, PlaywrightChromeBackend
from chess_engine import ChessEngine
from config import AutomationConfig, EngineConfig, find_stockfish_binary
from fen_generator import (
    board_matrix_to_placement,
    generate_fen,
    placement_to_board_matrix,
)
from game_manager import GameManager
from main import start_local_board_server
from move_validator import (
    get_game_outcome,
    infer_move_from_placement,
    is_legal_move,
    is_valid_fen,
    validate_placement,
    verify_move_applied,
)
from piece_recognition import PieceRecognizer


# ---------------------------------------------------------------------------
# 1. Orientation & Coordinate Tests
# ---------------------------------------------------------------------------

def test_white_and_black_orientation_fen_roundtrip():
    start_placement = chess.STARTING_BOARD_FEN
    white_matrix = placement_to_board_matrix(start_placement, orientation="white")
    assert white_matrix[0][0] == "r"  # a8 at top-left
    assert white_matrix[7][4] == "K"  # e1 at bottom-right-ish
    assert board_matrix_to_placement(white_matrix, orientation="white") == start_placement

    black_matrix = placement_to_board_matrix(start_placement, orientation="black")
    assert black_matrix[0][0] == "R"  # h1 at top-left
    assert black_matrix[7][3] == "k"  # e8 at bottom-left-ish (col 3)
    assert board_matrix_to_placement(black_matrix, orientation="black") == start_placement


def test_square_center_coordinates_for_both_orientations():
    region = BoardRegion(x=100, y=50, width=800, height=800)
    # White orientation: a8 is top-left (150, 100), h1 is bottom-right (850, 800)
    assert region.chess_square_center("a8", "white") == (150, 100)
    assert region.chess_square_center("h1", "white") == (850, 800)
    # Black orientation: h1 is top-left (150, 100), a8 is bottom-right (850, 800)
    assert region.chess_square_center("h1", "black") == (150, 100)
    assert region.chess_square_center("a8", "black") == (850, 800)


def test_generate_fen_full_string():
    matrix = placement_to_board_matrix(chess.STARTING_BOARD_FEN, orientation="white")
    fen = generate_fen(matrix, orientation="white", turn="w", castling="KQkq", en_passant="-", halfmove=0, fullmove=1)
    assert fen == chess.STARTING_FEN


# ---------------------------------------------------------------------------
# 2. Chess Rules: Normal Moves, Castling, En Passant, Promotion
# ---------------------------------------------------------------------------

def test_normal_move_inference_and_verification():
    board = chess.Board()
    next_board = board.copy()
    next_board.push_san("e4")

    inferred = infer_move_from_placement(board, next_board.board_fen())
    assert inferred == chess.Move.from_uci("e2e4")
    assert verify_move_applied(next_board, next_board.board_fen())


def test_castling_kingside_and_queenside():
    board = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
    kingside = board.copy()
    kingside.push_san("O-O")
    assert infer_move_from_placement(board, kingside.board_fen()) == chess.Move.from_uci("e1g1")

    queenside = board.copy()
    queenside.push_san("O-O-O")
    assert infer_move_from_placement(board, queenside.board_fen()) == chess.Move.from_uci("e1c1")


def test_en_passant_inference():
    board = chess.Board("rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3")
    ep_board = board.copy()
    ep_board.push_san("exd6")
    inferred = infer_move_from_placement(board, ep_board.board_fen())
    assert inferred == chess.Move.from_uci("e5d6")


def test_pawn_promotion_inference():
    board = chess.Board("4k3/P7/8/8/8/8/8/4K3 w - - 0 1")
    for promo_uci in ("a7a8q", "a7a8r", "a7a8b", "a7a8n"):
        promo_board = board.copy()
        promo_board.push(chess.Move.from_uci(promo_uci))
        inferred = infer_move_from_placement(board, promo_board.board_fen())
        assert inferred == chess.Move.from_uci(promo_uci)


# ---------------------------------------------------------------------------
# 3. Check, Checkmate, Draw Conditions, Invalid Moves
# ---------------------------------------------------------------------------

def test_check_and_checkmate_detection():
    # Fool's mate
    board = chess.Board()
    for san in ("f3", "e5", "g4", "Qh4#"):
        board.push_san(san)
    assert board.is_check()
    outcome = get_game_outcome(board)
    assert outcome is not None
    assert outcome.reason == "Checkmate"
    assert outcome.winner == "black"
    assert outcome.result_str == "0-1"


def test_draw_conditions():
    # Stalemate
    stalemate = chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")
    out1 = get_game_outcome(stalemate)
    assert out1 is not None and out1.reason == "Stalemate" and out1.result_str == "1/2-1/2"

    # Insufficient material (K vs K)
    insuff = chess.Board("4k3/8/8/8/8/8/8/4K3 w - - 0 1")
    out2 = get_game_outcome(insuff)
    assert out2 is not None and out2.reason == "Insufficient material" and out2.result_str == "1/2-1/2"


def test_invalid_moves_and_placements():
    board = chess.Board()
    assert not is_legal_move(board, chess.Move.from_uci("e2e5"))

    ok_missing_king, _ = validate_placement("8/8/8/8/8/8/8/4K3")
    assert not ok_missing_king

    ok_pawn_rank1, _ = validate_placement("4k3/8/8/8/8/8/8/P3K3")
    assert not ok_pawn_rank1

    ok_fen, _ = is_valid_fen("invalid fen string")
    assert not ok_fen


# ---------------------------------------------------------------------------
# 4. Stockfish Engine Integration
# ---------------------------------------------------------------------------

def test_stockfish_engine_finds_mate_in_one():
    sf = find_stockfish_binary()
    if not sf:
        pytest.skip("Stockfish binary not found")

    engine = ChessEngine(EngineConfig(stockfish_path=sf, skill_level=20, thinking_time=0.2))
    engine.start()
    try:
        board = chess.Board("6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1")
        res = engine.analyze_best_move(board)
        assert res.best_move == chess.Move.from_uci("e1e8")
        assert res.mate_in == 1
    finally:
        engine.stop()


# ---------------------------------------------------------------------------
# 5. Failure Modes: Browser Disconnect & Incorrect Board Recognition
# ---------------------------------------------------------------------------

def test_browser_connection_failure_handled_gracefully():
    mock_browser = MockBrowserBackend()  # disconnected initially
    engine = ChessEngine(EngineConfig(thinking_time=0.1))
    manager = GameManager(browser=mock_browser, engine=engine)

    with pytest.raises(BrowserDisconnectedError):
        manager.step_once()


def test_incorrect_board_recognition_recovery():
    # Create an empty checkerboard image (missing both kings -> invalid placement)
    mock_browser = MockBrowserBackend()
    mock_browser.connect()
    engine = ChessEngine(EngineConfig(thinking_time=0.1))
    manager = GameManager(browser=mock_browser, engine=engine)

    active = manager.step_once()
    assert active is True
    snap = manager.get_snapshot()
    assert "Recovering" in snap.ai_status
    assert len(manager.board.move_stack) == 0


# ---------------------------------------------------------------------------
# 6. Board Detector Synthetic Checkerboard Test
# ---------------------------------------------------------------------------

def test_board_detector_finds_embedded_checkerboard():
    canvas = Image.new("RGB", (900, 700), (30, 33, 36))
    draw = ImageDraw.Draw(canvas)
    bx, by, side = 120, 70, 480
    sq = side // 8
    for r in range(8):
        for c in range(8):
            color = (238, 238, 210) if (r + c) % 2 == 0 else (118, 150, 86)
            draw.rectangle([bx + c * sq, by + r * sq, bx + (c + 1) * sq, by + (r + 1) * sq], fill=color)
    draw.rectangle([bx - 2, by - 2, bx + side + 2, by + side + 2], outline=(50, 50, 50), width=2)

    detector = BoardDetector()
    region = detector.detect_board(canvas)
    assert region is not None
    assert abs(region.x - bx) <= 6
    assert abs(region.y - by) <= 6
    assert abs(region.width - side) <= 10


# ---------------------------------------------------------------------------
# 7. End-to-End Local Chessboard Browser Automation (White & Black)
# ---------------------------------------------------------------------------

def test_local_chessboard_end_to_end_white_and_black():
    sf = find_stockfish_binary()
    if not sf:
        pytest.skip("Stockfish binary not found")

    auto_cfg = AutomationConfig(local_server_port=8775, animation_delay=0.25, poll_interval=0.15)
    httpd = start_local_board_server(auto_cfg.local_server_host, auto_cfg.local_server_port)
    browser = PlaywrightChromeBackend(headless=True)
    engine = ChessEngine(EngineConfig(stockfish_path=sf, skill_level=12, thinking_time=0.15))

    try:
        browser.connect()
        browser.navigate(auto_cfg.local_board_url)
        engine.start()

        # Test playing as White
        manager = GameManager(browser=browser, engine=engine, config=auto_cfg)
        manager.set_playing_as("White")
        for _ in range(12):
            manager.step_once()
            if len(manager.board.move_stack) >= 4:
                break
            time.sleep(0.25)
        assert len(manager.board.move_stack) >= 4, f"Expected >=4 plies, got {manager.get_snapshot()}"

        # Test playing as Black (flip board + reset)
        browser.evaluate_js('window.__CHESS_TEST_API__.setOrientation("black"); window.__CHESS_TEST_API__.loadFen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");')
        time.sleep(0.2)
        browser.evaluate_js('window.__CHESS_TEST_API__.playBotMove();')  # White bot makes opening move
        time.sleep(0.25)

        manager_black = GameManager(
            browser=browser,
            engine=engine,
            recognizer=manager.recognizer,
            config=auto_cfg,
        )
        manager_black.set_playing_as("Black")
        manager_black.step_once()
        assert len(manager_black.board.move_stack) >= 2, f"Black failed: {manager_black.get_snapshot()}"
    finally:
        engine.stop()
        browser.disconnect()
        httpd.shutdown()
        httpd.server_close()
