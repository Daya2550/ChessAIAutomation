# Autonomous AI Chess Player (Antigravity + Stockfish)

An autonomous visual AI chess agent written in Python that observes a chessboard in Google Chrome (or a local test chessboard), recognizes all 64 squares and pieces using OpenCV, validates positions with `python-chess`, computes best moves via Stockfish UCI, executes mouse interactions, and visually verifies every move.

## Antigravity Browser Agent Capabilities & Architecture Note

- **Inspected Capability**: Antigravity's native `browser` subagent (`invoke_subagent(TypeName="browser", ...)`) is an AI-orchestrated subagent inside the Antigravity IDE/desktop runtime, rather than a standalone Python RPC library for synchronous pixel-level mouse/screenshot loops. Similarly, the public `google-antigravity` Python SDK manages agent chat sessions rather than direct Chrome DOM/mouse control.
- **Implemented Solution**: `browser_controller.py` provides a clean `BrowserBackend` abstraction with three supported backends:
  1. **`PlaywrightChromeBackend` (Default for Chrome / Local Testboard)**: Launches Google Chrome with a persistent profile (`.chrome_profile/`), allowing manual user login to `https://www.chess.com/play` without storing credentials, capturing fast viewport screenshots, and executing click/drag moves.
  2. **`AntigravityBridgeBackend` (`--mode bridge`)**: File-IPC bridge (`bridge/screenshot.png` & `bridge/command.json`) allowing Antigravity's native `browser` subagent to drive the built-in webview browser when orchestrated by an Antigravity session.
  3. **`MockBrowserBackend`**: Deterministic synthetic backend for unit and failure-mode testing.

## Project Structure

```text
play/
├── main.py                  # CLI entry point & local testboard HTTP server
├── config.py                # Engine/automation config & Stockfish auto-discovery
├── browser_controller.py    # Playwright Chrome, Antigravity Bridge, and Mock backends
├── board_detector.py        # OpenCV checkerboard detection, square slicing & orientation
├── piece_recognition.py     # Dual mask+gradient template matching & shape fallback
├── fen_generator.py         # 8x8 visual matrix <-> FEN conversion
├── move_validator.py        # python-chess rule validation, move inference & outcomes
├── chess_engine.py          # Stockfish UCI wrapper (difficulty, thinking time, eval)
├── move_executor.py         # Coordinate mapping, click/drag, promotion & verification
├── game_manager.py          # Autonomous observe-think-act-verify state machine
├── dashboard.py             # Tkinter live control & telemetry dashboard
├── local_board/
│   └── index.html           # Self-contained HTML/JS local chessboard for testing
├── stockfish/               # Downloaded Stockfish 19 Windows executable
├── tests/
│   └── test_chess_agent.py  # Unit, Stockfish, failure-recovery & E2E tests
└── requirements.txt
```

## Installation & Configuration

1. Create/activate the virtual environment and install dependencies:
   ```powershell
   py -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
2. Stockfish 19 is included in `.\stockfish\` and auto-discovered by `config.py` (or set `STOCKFISH_PATH` to a custom binary).

## Launching the Application

- **Local Test Chessboard + Dashboard (Recommended First)**:
  ```powershell
  .\.venv\Scripts\python.exe main.py --mode local
  ```
- **Google Chrome on Chess.com (`https://www.chess.com/play`) + Dashboard**:
  ```powershell
  .\.venv\Scripts\python.exe main.py --mode chesscom
  ```
  Click **Start Game** in the dashboard, sign in manually in Chrome if prompted, and start a bot/practice game.
- **Automated Headless Local Smoke Test**:
  ```powershell
  .\.venv\Scripts\python.exe main.py --headless-test
  ```

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

## Safety & Fair-Play Notice

- Never stores login credentials; sign in manually.
- Does not bypass CAPTCHAs or anti-bot checks.
- Do not use automation in competitive rated online games where prohibited by platform rules.
"# ChessAIAutomation" 
"# ChessAutomation" 
