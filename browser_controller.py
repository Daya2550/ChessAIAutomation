"""Browser automation backends (Playwright Chrome, Antigravity Bridge, and Mock)."""

from __future__ import annotations

import io
import json
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable, Optional, Tuple

from PIL import Image, ImageDraw

from config import BRIDGE_DIR, CHROME_PROFILE_DIR


class BrowserDisconnectedError(RuntimeError):
    """Raised when the browser connection is lost or unavailable."""


class BrowserBackend(ABC):
    """Abstract interface for browser screenshot capture and mouse interaction."""

    @abstractmethod
    def connect(self) -> None:
        """Establish a connection to the browser."""

    @abstractmethod
    def disconnect(self) -> None:
        """Close the browser connection."""

    @abstractmethod
    def is_connected(self) -> bool:
        """Return True if the browser is currently connected and responsive."""

    @abstractmethod
    def navigate(self, url: str) -> None:
        """Navigate the active tab to the given URL."""

    @abstractmethod
    def capture_screenshot(self) -> Image.Image:
        """Capture the current browser viewport as a PIL RGB Image."""

    @abstractmethod
    def click(self, x: int, y: int) -> None:
        """Click at viewport coordinates (x, y)."""

    @abstractmethod
    def drag(self, x1: int, y1: int, x2: int, y2: int) -> None:
        """Drag from (x1, y1) to (x2, y2) in viewport coordinates."""

    @abstractmethod
    def get_viewport_size(self) -> Tuple[int, int]:
        """Return (width, height) of the browser viewport."""

    def click_selector(self, selector: str) -> bool:
        """Optional DOM selector click for promotion dialogs; returns True if clicked."""
        return False

    def evaluate_js(self, script: str) -> Any:
        """Optional JS evaluation helper (used in local test mode)."""
        return None


class PlaywrightChromeBackend(BrowserBackend):
    """Controls Google Chrome via Playwright with a persistent user profile.

    Allows the user to sign in manually without storing credentials.
    """

    def __init__(
        self,
        headless: bool = False,
        user_data_dir: Optional[Path] = None,
        viewport: Tuple[int, int] = (1280, 860),
    ) -> None:
        self.headless = headless
        self.user_data_dir = Path(user_data_dir or CHROME_PROFILE_DIR)
        self.viewport = viewport
        self._pw: Any = None
        self._context: Any = None
        self._page: Any = None
        self._last_screenshot_size: Optional[Tuple[int, int]] = None

    def connect(self) -> None:
        if self.is_connected():
            return
        from playwright.sync_api import sync_playwright

        self.user_data_dir.mkdir(parents=True, exist_ok=True)
        self._pw = sync_playwright().start()
        launch_kwargs = {
            "user_data_dir": str(self.user_data_dir),
            "headless": self.headless,
            "viewport": {"width": self.viewport[0], "height": self.viewport[1]},
            "args": ["--disable-blink-features=AutomationControlled"],
        }
        for ch in ("chrome", "msedge"):
            try:
                self._context = self._pw.chromium.launch_persistent_context(
                    channel=ch, **launch_kwargs
                )
                break
            except Exception:
                try:
                    browser = self._pw.chromium.launch(
                        channel=ch,
                        headless=self.headless,
                        args=["--disable-blink-features=AutomationControlled"],
                    )
                    self._context = browser.new_context(
                        viewport={"width": self.viewport[0], "height": self.viewport[1]}
                    )
                    break
                except Exception:
                    continue
        if self._context is None:
            raise BrowserDisconnectedError(
                "Could not launch Google Chrome or Microsoft Edge. Please ensure Chrome or Edge is installed."
            )

        pages = self._context.pages
        self._page = pages[0] if pages else self._context.new_page()

    def disconnect(self) -> None:
        try:
            if self._context is not None:
                self._context.close()
        except Exception:
            pass
        try:
            if self._pw is not None:
                self._pw.stop()
        except Exception:
            pass
        self._page = None
        self._context = None
        self._pw = None

    def is_connected(self) -> bool:
        if self._page is None or self._context is None:
            return False
        try:
            return not self._page.is_closed()
        except Exception:
            return False

    def _require_page(self) -> Any:
        if not self.is_connected():
            raise BrowserDisconnectedError("Browser is not connected.")
        return self._page

    def navigate(self, url: str) -> None:
        page = self._require_page()
        try:
            page.goto(url, wait_until="domcontentloaded", timeout=30000)
        except Exception as exc:
            if not self.is_connected():
                raise BrowserDisconnectedError("Browser disconnected during navigation.") from exc
            raise

    def capture_screenshot(self) -> Image.Image:
        page = self._require_page()
        try:
            png_bytes = page.screenshot(type="png")
            img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
            self._last_screenshot_size = img.size
            return img
        except Exception as exc:
            raise BrowserDisconnectedError("Failed to capture browser screenshot.") from exc

    def _to_viewport_coords(self, x: int, y: int) -> Tuple[float, float]:
        """Map screenshot pixel coordinates to CSS viewport coordinates."""
        if self._last_screenshot_size is None:
            return float(x), float(y)
        img_w, img_h = self._last_screenshot_size
        vp_w, vp_h = self.get_viewport_size()
        if img_w <= 0 or img_h <= 0:
            return float(x), float(y)
        return x * (vp_w / img_w), y * (vp_h / img_h)

    def click(self, x: int, y: int) -> None:
        page = self._require_page()
        vx, vy = self._to_viewport_coords(x, y)
        try:
            page.mouse.move(vx, vy)
            page.mouse.down()
            time.sleep(0.04)
            page.mouse.up()
        except Exception as exc:
            raise BrowserDisconnectedError("Browser disconnected during click.") from exc

    def drag(self, x1: int, y1: int, x2: int, y2: int) -> None:
        page = self._require_page()
        vx1, vy1 = self._to_viewport_coords(x1, y1)
        vx2, vy2 = self._to_viewport_coords(x2, y2)
        try:
            page.mouse.move(vx1, vy1)
            page.mouse.down()
            time.sleep(0.06)
            page.mouse.move(vx2, vy2, steps=15)
            time.sleep(0.06)
            page.mouse.up()
        except Exception as exc:
            raise BrowserDisconnectedError("Browser disconnected during drag.") from exc

    def get_viewport_size(self) -> Tuple[int, int]:
        page = self._require_page()
        vp = page.viewport_size
        if vp:
            return int(vp["width"]), int(vp["height"])
        return self.viewport

    def click_selector(self, selector: str) -> bool:
        page = self._require_page()
        try:
            loc = page.locator(selector).first
            if loc.count() > 0 and loc.is_visible():
                loc.click()
                return True
        except Exception:
            return False
        return False

    def evaluate_js(self, script: str) -> Any:
        page = self._require_page()
        return page.evaluate(script)


class AntigravityBridgeBackend(BrowserBackend):
    """File-IPC bridge for Antigravity's native Browser Agent subagent.

    Antigravity's built-in `browser` subagent is an AI subagent rather than a direct
    Python RPC library. This bridge exchanges screenshots (`screenshot.png`) and
    click/drag commands (`command.json`) with an active Antigravity session.
    """

    def __init__(self, bridge_dir: Optional[Path] = None, timeout: float = 15.0) -> None:
        self.bridge_dir = Path(bridge_dir or BRIDGE_DIR)
        self.timeout = timeout
        self._connected = False

    @property
    def screenshot_path(self) -> Path:
        return self.bridge_dir / "screenshot.png"

    @property
    def command_path(self) -> Path:
        return self.bridge_dir / "command.json"

    @property
    def ack_path(self) -> Path:
        return self.bridge_dir / "ack.json"

    def connect(self) -> None:
        self.bridge_dir.mkdir(parents=True, exist_ok=True)
        self._connected = True

    def disconnect(self) -> None:
        self._connected = False

    def is_connected(self) -> bool:
        return self._connected and self.bridge_dir.exists()

    def navigate(self, url: str) -> None:
        self._send_command({"action": "navigate", "url": url})

    def capture_screenshot(self) -> Image.Image:
        if not self.is_connected():
            raise BrowserDisconnectedError("Antigravity bridge is not connected.")
        if not self.screenshot_path.exists():
            raise BrowserDisconnectedError(
                f"Waiting for Antigravity Browser Agent screenshot at {self.screenshot_path}"
            )
        return Image.open(self.screenshot_path).convert("RGB")

    def click(self, x: int, y: int) -> None:
        self._send_command({"action": "click", "x": x, "y": y})

    def drag(self, x1: int, y1: int, x2: int, y2: int) -> None:
        self._send_command({"action": "drag", "x1": x1, "y1": y1, "x2": x2, "y2": y2})

    def get_viewport_size(self) -> Tuple[int, int]:
        if self.screenshot_path.exists():
            with Image.open(self.screenshot_path) as img:
                return img.size
        return (1280, 800)

    def _send_command(self, payload: dict) -> None:
        if not self.is_connected():
            raise BrowserDisconnectedError("Antigravity bridge is not connected.")
        payload["timestamp"] = time.time()
        self.command_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


class MockBrowserBackend(BrowserBackend):
    """In-memory synthetic browser backend for deterministic unit & failure tests."""

    def __init__(
        self,
        screenshot_provider: Optional[Callable[[], Image.Image]] = None,
        on_click: Optional[Callable[[int, int], None]] = None,
    ) -> None:
        self._connected = False
        self._screenshot_provider = screenshot_provider
        self._on_click = on_click
        self.clicks: list[Tuple[int, int]] = []
        self.drags: list[Tuple[int, int, int, int]] = []
        self.current_url: str = ""

    def connect(self) -> None:
        self._connected = True

    def disconnect(self) -> None:
        self._connected = False

    def is_connected(self) -> bool:
        return self._connected

    def navigate(self, url: str) -> None:
        if not self._connected:
            raise BrowserDisconnectedError("Mock browser disconnected.")
        self.current_url = url

    def capture_screenshot(self) -> Image.Image:
        if not self._connected:
            raise BrowserDisconnectedError("Mock browser disconnected.")
        if self._screenshot_provider is not None:
            return self._screenshot_provider()
        img = Image.new("RGB", (640, 640), (30, 30, 30))
        draw = ImageDraw.Draw(img)
        for r in range(8):
            for c in range(8):
                color = (238, 238, 210) if (r + c) % 2 == 0 else (118, 150, 86)
                draw.rectangle([c * 80, r * 80, (c + 1) * 80, (r + 1) * 80], fill=color)
        return img

    def click(self, x: int, y: int) -> None:
        if not self._connected:
            raise BrowserDisconnectedError("Mock browser disconnected.")
        self.clicks.append((x, y))
        if self._on_click is not None:
            self._on_click(x, y)

    def drag(self, x1: int, y1: int, x2: int, y2: int) -> None:
        if not self._connected:
            raise BrowserDisconnectedError("Mock browser disconnected.")
        self.drags.append((x1, y1, x2, y2))

    def get_viewport_size(self) -> Tuple[int, int]:
        return (640, 640)
