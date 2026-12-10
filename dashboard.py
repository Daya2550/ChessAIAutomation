"""Clean Tkinter control dashboard for the Autonomous AI Chess Player."""

from __future__ import annotations

import http.server
import tkinter as tk
from tkinter import ttk
from typing import Callable, Optional

from config import AutomationConfig
from game_manager import GameManager, GameSnapshot


class ChessDashboard:
    """GUI dashboard displaying live game state and controlling the AI agent."""

    def __init__(
        self,
        manager: GameManager,
        navigate_url: Optional[str] = None,
        initial_mode: str = "chesscom",
        auto_cfg: Optional[AutomationConfig] = None,
        server_starter: Optional[Callable[[str, int], http.server.ThreadingHTTPServer]] = None,
        httpd: Optional[http.server.ThreadingHTTPServer] = None,
    ) -> None:
        self.manager = manager
        self.navigate_url = navigate_url
        self.auto_cfg = auto_cfg or AutomationConfig()
        self.server_starter = server_starter
        self.httpd = httpd
        self.initial_mode = initial_mode

        self.root = tk.Tk()
        self.root.title("Autonomous AI Chess Player - DJ")
        self.root.geometry("760x600")
        self.root.configure(bg="#1e2124")

        from config import BUNDLE_ROOT
        ico_path = BUNDLE_ROOT / "assets" / "chess_ai.ico"
        if ico_path.is_file():
            try:
                self.root.iconbitmap(str(ico_path))
            except Exception:
                pass

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self._poll_snapshot()

    def _build_ui(self) -> None:
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TFrame", background="#1e2124")
        style.configure("Card.TFrame", background="#2b2e33", relief="flat")
        style.configure("TLabel", background="#2b2e33", foreground="#f3f4f6", font=("Segoe UI", 10))
        style.configure("Header.TLabel", background="#1e2124", foreground="#ffffff", font=("Segoe UI", 15, "bold"))
        style.configure("Section.TLabel", background="#2b2e33", foreground="#9ca3af", font=("Segoe UI", 9, "bold"))

        main_frame = ttk.Frame(self.root, padding=14)
        main_frame.pack(fill="both", expand=True)

        ttk.Label(main_frame, text="Autonomous AI Chess Player", style="Header.TLabel").pack(anchor="w", pady=(0, 10))

        # Controls Bar
        ctrl_card = ttk.Frame(main_frame, style="Card.TFrame", padding=12)
        ctrl_card.pack(fill="x", pady=(0, 10))

        btn_frame = ttk.Frame(ctrl_card, style="Card.TFrame")
        btn_frame.pack(fill="x", pady=(0, 10))

        self.start_btn = tk.Button(btn_frame, text="Start Game", bg="#7fa650", fg="#fff", font=("Segoe UI", 9, "bold"), padx=12, pady=5, bd=0, command=self._on_start)
        self.pause_btn = tk.Button(btn_frame, text="Pause", bg="#d97706", fg="#fff", font=("Segoe UI", 9, "bold"), padx=12, pady=5, bd=0, command=self.manager.pause)
        self.resume_btn = tk.Button(btn_frame, text="Resume", bg="#2563eb", fg="#fff", font=("Segoe UI", 9, "bold"), padx=12, pady=5, bd=0, command=self.manager.resume)
        self.stop_btn = tk.Button(btn_frame, text="Stop", bg="#dc2626", fg="#fff", font=("Segoe UI", 9, "bold"), padx=12, pady=5, bd=0, command=self._on_stop)
        self.restart_btn = tk.Button(btn_frame, text="Restart", bg="#4b5563", fg="#fff", font=("Segoe UI", 9, "bold"), padx=12, pady=5, bd=0, command=self.manager.restart)
        self.stop_srv_btn = tk.Button(btn_frame, text="Stop Server", bg="#7f1d1d", fg="#fff", font=("Segoe UI", 9, "bold"), padx=12, pady=5, bd=0, command=self._on_stop_server)

        for b in (self.start_btn, self.pause_btn, self.resume_btn, self.stop_btn, self.restart_btn, self.stop_srv_btn):
            b.pack(side="left", padx=(0, 8))

        # Settings Row
        settings_frame = ttk.Frame(ctrl_card, style="Card.TFrame")
        settings_frame.pack(fill="x")

        ttk.Label(settings_frame, text="Mode:").pack(side="left", padx=(0, 6))
        self.mode_var = tk.StringVar(value="Local Board" if self.initial_mode == "local" else "Chess.com")
        mode_cb = ttk.Combobox(settings_frame, textvariable=self.mode_var, values=["Chess.com", "Local Board"], state="readonly", width=11)
        mode_cb.pack(side="left", padx=(0, 12))

        ttk.Label(settings_frame, text="Playing As:").pack(side="left", padx=(0, 6))
        self.color_var = tk.StringVar(value="White")
        color_cb = ttk.Combobox(settings_frame, textvariable=self.color_var, values=["White", "Black"], state="readonly", width=8)
        color_cb.pack(side="left", padx=(0, 16))
        color_cb.bind("<<ComboboxSelected>>", lambda _e: self.manager.set_playing_as(self.color_var.get()))

        ttk.Label(settings_frame, text="Difficulty (0-20):").pack(side="left", padx=(0, 6))
        self.diff_var = tk.IntVar(value=self.manager.engine.config.skill_level)
        diff_spin = tk.Spinbox(settings_frame, from_=0, to=20, textvariable=self.diff_var, width=5, command=self._on_diff_change)
        diff_spin.pack(side="left", padx=(0, 16))

        ttk.Label(settings_frame, text="Thinking Time (s):").pack(side="left", padx=(0, 6))
        self.time_var = tk.DoubleVar(value=self.manager.engine.config.thinking_time)
        time_spin = tk.Spinbox(settings_frame, from_=0.1, to=10.0, increment=0.1, textvariable=self.time_var, width=6, command=self._on_time_change)
        time_spin.pack(side="left")

        # Status Grid + Move History
        body_frame = ttk.Frame(main_frame)
        body_frame.pack(fill="both", expand=True)

        status_card = ttk.Frame(body_frame, style="Card.TFrame", padding=12)
        status_card.pack(side="left", fill="both", expand=True, padx=(0, 10))

        ttk.Label(status_card, text="LIVE TELEMETRY", style="Section.TLabel").grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 8))

        self.vars = {
            "browser": tk.StringVar(value="Disconnected"),
            "ai": tk.StringVar(value="Idle"),
            "playing_as": tk.StringVar(value="White"),
            "turn": tk.StringVar(value="White"),
            "best_move": tk.StringVar(value="-"),
            "eval": tk.StringVar(value="0.00"),
            "outcome": tk.StringVar(value="-"),
            "error": tk.StringVar(value="None"),
        }

        rows = [
            ("Browser Status:", "browser"),
            ("AI Status:", "ai"),
            ("Playing As:", "playing_as"),
            ("Current Turn:", "turn"),
            ("Best Move:", "best_move"),
            ("Evaluation Score:", "eval"),
            ("Game Outcome:", "outcome"),
            ("Last Error:", "error"),
        ]
        for idx, (label, key) in enumerate(rows, start=1):
            ttk.Label(status_card, text=label).grid(row=idx, column=0, sticky="w", pady=4, padx=(0, 10))
            ttk.Label(status_card, textvariable=self.vars[key]).grid(row=idx, column=1, sticky="w", pady=4)

        ttk.Label(status_card, text="Current FEN:", style="Section.TLabel").grid(row=10, column=0, columnspan=2, sticky="w", pady=(12, 4))
        self.fen_text = tk.Text(status_card, height=3, width=42, bg="#1b1d20", fg="#d1d5db", font=("Consolas", 9), wrap="char", bd=0)
        self.fen_text.grid(row=11, column=0, columnspan=2, sticky="ew")
        self.fen_text.configure(state="disabled")

        history_card = ttk.Frame(body_frame, style="Card.TFrame", padding=12)
        history_card.pack(side="right", fill="both", expand=False)
        ttk.Label(history_card, text="MOVE HISTORY", style="Section.TLabel").pack(anchor="w", pady=(0, 8))

        self.history_list = tk.Listbox(history_card, width=26, bg="#1b1d20", fg="#f3f4f6", font=("Consolas", 10), bd=0, highlightthickness=0)
        self.history_list.pack(fill="both", expand=True)

    def _on_start(self) -> None:
        self._on_diff_change()
        self._on_time_change()
        self.manager.set_playing_as(self.color_var.get())
        if self.mode_var.get() == "Local Board":
            if self.httpd is None and self.server_starter is not None:
                self.httpd = self.server_starter(
                    self.auto_cfg.local_server_host, self.auto_cfg.local_server_port
                )
            self.navigate_url = self.auto_cfg.local_board_url
        else:
            self.navigate_url = self.auto_cfg.target_url
        self.manager.start(navigate_url=self.navigate_url)

    def _on_stop(self) -> None:
        self.manager.stop()

    def _shutdown_all(self) -> None:
        self.manager.stop()
        self.manager.browser.disconnect()
        if self.httpd is not None:
            try:
                self.httpd.shutdown()
                self.httpd.server_close()
            except Exception:
                pass
            self.httpd = None

    def _on_stop_server(self) -> None:
        self._shutdown_all()
        self.root.destroy()

    def _on_close(self) -> None:
        self._shutdown_all()
        self.root.destroy()

    def _on_diff_change(self) -> None:
        try:
            self.manager.set_difficulty(int(self.diff_var.get()))
        except ValueError:
            pass

    def _on_time_change(self) -> None:
        try:
            self.manager.set_thinking_time(float(self.time_var.get()))
        except ValueError:
            pass

    def _poll_snapshot(self) -> None:
        snap = self.manager.get_snapshot()
        self._apply_snapshot(snap)
        self.root.after(200, self._poll_snapshot)

    def _apply_snapshot(self, snap: GameSnapshot) -> None:
        self.vars["browser"].set(snap.browser_status)
        self.vars["ai"].set(snap.ai_status)
        self.vars["playing_as"].set(snap.playing_as)
        self.vars["turn"].set(snap.current_turn)
        self.vars["best_move"].set(snap.best_move)
        self.vars["eval"].set(snap.eval_score)
        self.vars["outcome"].set(snap.game_over_reason or "-")
        self.vars["error"].set(snap.last_error or "None")

        self.fen_text.configure(state="normal")
        self.fen_text.delete("1.0", "end")
        self.fen_text.insert("1.0", snap.current_fen)
        self.fen_text.configure(state="disabled")

        if self.history_list.size() != len(snap.move_history):
            self.history_list.delete(0, "end")
            for item in snap.move_history:
                self.history_list.insert("end", item)
            if snap.move_history:
                self.history_list.see("end")

    def run(self) -> None:
        self.root.mainloop()
