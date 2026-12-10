"""Entry point for the Autonomous AI Chess Player."""

from __future__ import annotations

import argparse
import functools
import http.server
import socketserver
import threading
import time
from typing import Optional

from browser_controller import (
    AntigravityBridgeBackend,
    BrowserBackend,
    PlaywrightChromeBackend,
)
from chess_engine import ChessEngine
from config import AutomationConfig, EngineConfig, LOCAL_BOARD_DIR
from game_manager import GameManager


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        pass


def start_local_board_server(host: str, port: int) -> http.server.ThreadingHTTPServer:
    """Serve the local_board directory on a background thread."""
    handler = functools.partial(QuietHandler, directory=str(LOCAL_BOARD_DIR))
    http.server.ThreadingHTTPServer.allow_reuse_address = True
    httpd = http.server.ThreadingHTTPServer((host, port), handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd


def build_backend(mode: str, headless: bool = False) -> BrowserBackend:
    if mode == "bridge":
        return AntigravityBridgeBackend()
    return PlaywrightChromeBackend(headless=headless)


def run_headless_smoke_test(auto_cfg: AutomationConfig, eng_cfg: EngineConfig) -> int:
    """Run an automated local end-to-end game test against local_board/index.html."""
    httpd = start_local_board_server(auto_cfg.local_server_host, auto_cfg.local_server_port)
    browser = PlaywrightChromeBackend(headless=True)
    engine = ChessEngine(eng_cfg)
    manager = GameManager(browser=browser, engine=engine, config=auto_cfg)
    try:
        browser.connect()
        browser.navigate(auto_cfg.local_board_url)
        engine.start()
        manager.set_playing_as("White")

        # Play 6 full plies (3 AI moves + 3 bot responses) to verify end-to-end loop
        ai_moves = 0
        steps = 0
        while ai_moves < 3 and steps < 25:
            prev_len = len(manager.board.move_stack)
            active = manager.step_once()
            if len(manager.board.move_stack) > prev_len and manager.board.turn != manager.playing_color:
                ai_moves += 1
            if not active:
                break
            steps += 1
            time.sleep(0.25)

        snap = manager.get_snapshot()
        print(f"Smoke test complete: moves={snap.move_history}, eval={snap.eval_score}, fen={snap.current_fen}")
        return 0 if ai_moves >= 3 else 1
    finally:
        manager.stop()
        browser.disconnect()
        httpd.shutdown()
        httpd.server_close()


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Autonomous AI Chess Player")
    parser.add_argument(
        "--mode",
        choices=["local", "chesscom", "bridge"],
        default="chesscom",
        help="Target browser mode: local testboard, chess.com/play, or Antigravity bridge.",
    )
    parser.add_argument("--difficulty", type=int, default=10, help="Stockfish Skill Level (0-20).")
    parser.add_argument("--thinking-time", type=float, default=0.5, help="Thinking time in seconds.")
    parser.add_argument("--headless-test", action="store_true", help="Run automated local E2E smoke test.")
    args = parser.parse_args(argv)

    auto_cfg = AutomationConfig()
    eng_cfg = EngineConfig(skill_level=args.difficulty, thinking_time=args.thinking_time)

    if args.headless_test:
        return run_headless_smoke_test(auto_cfg, eng_cfg)

    httpd = None
    target_url = auto_cfg.target_url
    if args.mode == "local":
        httpd = start_local_board_server(auto_cfg.local_server_host, auto_cfg.local_server_port)
        target_url = auto_cfg.local_board_url

    browser = build_backend(args.mode, headless=False)
    engine = ChessEngine(eng_cfg)
    manager = GameManager(browser=browser, engine=engine, config=auto_cfg)

    from dashboard import ChessDashboard

    dashboard = None
    try:
        dashboard = ChessDashboard(
            manager=manager,
            navigate_url=target_url,
            initial_mode=args.mode,
            auto_cfg=auto_cfg,
            server_starter=start_local_board_server,
            httpd=httpd,
        )
        dashboard.run()
    finally:
        if dashboard is not None and getattr(dashboard, "httpd", None) is not None:
            try:
                dashboard.httpd.shutdown()
                dashboard.httpd.server_close()
            except Exception:
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
