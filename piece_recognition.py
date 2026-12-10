"""Visual chess piece recognition from 64 sliced square images."""

from __future__ import annotations

from dataclasses import dataclass
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


TEMPLATE_SIZE = 48
_BASE_DIR = (
    Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
    if getattr(sys, "frozen", False)
    else Path(__file__).resolve().parent
)
DEFAULT_TEMPLATE_PATH = _BASE_DIR / "templates" / "chesscom_neo.npz"


@dataclass
class RecognitionResult:
    """Recognized 8x8 board matrix with per-square confidence scores."""

    matrix: List[List[Optional[str]]]
    confidences: List[List[float]]
    min_confidence: float
    mean_confidence: float


class PieceRecognizer:
    """Recognizes empty squares and all 12 chess piece classes from square images.

    Supports both calibrated template matching (e.g. auto-calibrated from a starting
    board on any theme) and a deterministic silhouette/shape fallback classifier.
    """

    def __init__(self, template_path: Optional[Path] = DEFAULT_TEMPLATE_PATH) -> None:
        self.templates: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        if template_path is not None and Path(template_path).is_file():
            self.load_templates(Path(template_path))

    def save_templates(self, path: Path) -> None:
        """Persist calibrated piece templates to disk."""
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {}
        for sym, (mask, grad) in self.templates.items():
            arrays[f"{sym}_mask"] = mask
            arrays[f"{sym}_grad"] = grad
        np.savez_compressed(path, **arrays)

    def load_templates(self, path: Path) -> None:
        """Load calibrated piece templates from disk."""
        with np.load(path) as data:
            syms = {k.split("_")[0] for k in data.files}
            for sym in syms:
                self.templates[sym] = (data[f"{sym}_mask"], data[f"{sym}_grad"])

    @property
    def is_calibrated(self) -> bool:
        return len(self.templates) >= 12

    def detect_starting_orientation(self, squares: List[List[np.ndarray]]) -> Optional[str]:
        """Detect if the 8x8 squares represent a standard starting position.

        Uses only occupancy and piece color (white vs black), which are invariant
        to piece-type template calibration. Returns 'white', 'black', or None.
        """
        color_grid: List[List[Optional[str]]] = []
        for r in range(8):
            row_colors: List[Optional[str]] = []
            for c in range(8):
                _, fg_gray, occupancy = self._segment_foreground(squares[r][c])
                if occupancy < 0.035:
                    row_colors.append(None)
                else:
                    row_colors.append("w" if self._classify_piece_color(fg_gray) else "b")
            color_grid.append(row_colors)

        # Middle 4 ranks must be empty
        for r in range(2, 6):
            if any(cell is not None for cell in color_grid[r]):
                return None

        top_colors = [cell for r in (0, 1) for cell in color_grid[r]]
        bot_colors = [cell for r in (6, 7) for cell in color_grid[r]]

        if all(c == "b" for c in top_colors) and all(c == "w" for c in bot_colors):
            return "white"
        if all(c == "w" for c in top_colors) and all(c == "b" for c in bot_colors):
            return "black"
        return None

    def calibrate_from_starting_board(
        self,
        squares: List[List[np.ndarray]],
        orientation: str = "white",
    ) -> None:
        """Extract normalized templates for all 12 piece types from a starting position."""
        back_rank = ["R", "N", "B", "Q", "K", "B", "N", "R"]
        if orientation == "black":
            back_rank = list(reversed(back_rank))
            white_back_row, white_pawn_row = 0, 1
            black_back_row, black_pawn_row = 7, 6
        else:
            white_back_row, white_pawn_row = 7, 6
            black_back_row, black_pawn_row = 0, 1

        mask_samples: Dict[str, List[np.ndarray]] = {}
        gray_samples: Dict[str, List[np.ndarray]] = {}
        for col in range(8):
            w_sym = back_rank[col]
            b_sym = w_sym.lower()
            m_w, g_w = self._extract_features(squares[white_back_row][col])
            mask_samples.setdefault(w_sym, []).append(m_w)
            gray_samples.setdefault(w_sym, []).append(g_w)

            m_b, g_b = self._extract_features(squares[black_back_row][col])
            mask_samples.setdefault(b_sym, []).append(m_b)
            gray_samples.setdefault(b_sym, []).append(g_b)

            m_wp, g_wp = self._extract_features(squares[white_pawn_row][col])
            mask_samples.setdefault("P", []).append(m_wp)
            gray_samples.setdefault("P", []).append(g_wp)

            m_bp, g_bp = self._extract_features(squares[black_pawn_row][col])
            mask_samples.setdefault("p", []).append(m_bp)
            gray_samples.setdefault("p", []).append(g_bp)

        for sym in mask_samples:
            avg_mask = np.mean(np.stack(mask_samples[sym], axis=0), axis=0).astype(np.float32)
            avg_gray = np.mean(np.stack(gray_samples[sym], axis=0), axis=0).astype(np.float32)
            self.templates[sym] = (avg_mask, avg_gray)

    def recognize_board(self, squares: List[List[np.ndarray]]) -> RecognitionResult:
        """Classify all 64 squares into piece symbols ('P'..'k') or None."""
        matrix: List[List[Optional[str]]] = []
        confidences: List[List[float]] = []
        all_confs: List[float] = []

        for r in range(8):
            row_syms: List[Optional[str]] = []
            row_confs: List[float] = []
            for c in range(8):
                sym, conf = self.recognize_square(squares[r][c], forbid_pawn=(r in (0, 7)))
                row_syms.append(sym)
                row_confs.append(conf)
                all_confs.append(conf)
            matrix.append(row_syms)
            confidences.append(row_confs)

        return RecognitionResult(
            matrix=matrix,
            confidences=confidences,
            min_confidence=min(all_confs) if all_confs else 0.0,
            mean_confidence=float(np.mean(all_confs)) if all_confs else 0.0,
        )

    def recognize_square(
        self, square_rgb: np.ndarray, forbid_pawn: bool = False
    ) -> Tuple[Optional[str], float]:
        """Classify a single square image as (piece_symbol_or_None, confidence)."""
        fg_mask, fg_pixels_gray, occupancy_ratio = self._segment_foreground(square_rgb)
        if occupancy_ratio < 0.035:
            return None, min(1.0, 1.0 - occupancy_ratio * 10.0)

        is_white = self._classify_piece_color(fg_pixels_gray)

        if self.is_calibrated:
            _, gray_norm = self._extract_features(square_rgb)
            sym, conf = self._match_template(fg_mask, gray_norm, is_white, forbid_pawn=forbid_pawn)
            if conf >= 0.45:
                return sym, conf

        return self._classify_by_shape(fg_mask, is_white)

    @staticmethod
    def _sample_background_color(square_rgb: np.ndarray) -> np.ndarray:
        """Estimate the square's background color from its four corner patches."""
        h, w = square_rgb.shape[:2]
        pad = max(2, min(h, w) // 10)
        corners = np.concatenate(
            [
                square_rgb[:pad, :pad].reshape(-1, 3),
                square_rgb[:pad, w - pad :].reshape(-1, 3),
                square_rgb[h - pad :, :pad].reshape(-1, 3),
                square_rgb[h - pad :, w - pad :].reshape(-1, 3),
            ],
            axis=0,
        )
        return np.median(corners, axis=0)

    def _segment_foreground(
        self, square_rgb: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """Separate piece pixels from the square background."""
        h, w = square_rgb.shape[:2]
        bg = self._sample_background_color(square_rgb)
        diff = np.linalg.norm(square_rgb.astype(np.float32) - bg.astype(np.float32), axis=2)

        # Ignore outer 10% border to avoid coordinate labels or selection borders
        margin_y = max(2, int(h * 0.10))
        margin_x = max(2, int(w * 0.10))
        interior = diff[margin_y : h - margin_y, margin_x : w - margin_x]
        fg_bool = interior > 28.0

        occupancy = float(np.mean(fg_bool))
        gray = cv2.cvtColor(square_rgb, cv2.COLOR_RGB2GRAY)
        fg_pixels_gray = gray[margin_y : h - margin_y, margin_x : w - margin_x][fg_bool]

        mask = (fg_bool.astype(np.float32)) * 255.0
        resized = cv2.resize(mask, (TEMPLATE_SIZE, TEMPLATE_SIZE), interpolation=cv2.INTER_AREA)
        return resized / 255.0, fg_pixels_gray, occupancy

    def _extract_features(self, square_rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        mask, _, _ = self._segment_foreground(square_rgb)
        h, w = square_rgb.shape[:2]
        my, mx = max(2, int(h * 0.10)), max(2, int(w * 0.10))
        gray = cv2.cvtColor(square_rgb[my : h - my, mx : w - mx], cv2.COLOR_RGB2GRAY)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad = np.hypot(gx, gy)
        max_g = float(grad.max())
        if max_g > 1e-5:
            grad = grad / max_g
        grad_resized = cv2.resize(grad.astype(np.float32), (TEMPLATE_SIZE, TEMPLATE_SIZE), interpolation=cv2.INTER_AREA)
        return mask, grad_resized

    def _extract_mask(self, square_rgb: np.ndarray) -> np.ndarray:
        mask, _, _ = self._segment_foreground(square_rgb)
        return mask

    @staticmethod
    def _classify_piece_color(fg_pixels_gray: np.ndarray) -> bool:
        """Return True if the piece is White, False if Black."""
        if fg_pixels_gray.size == 0:
            return True
        # White pieces have bright interior pixels; black pieces are predominantly dark.
        p75 = float(np.percentile(fg_pixels_gray, 75))
        median = float(np.median(fg_pixels_gray))
        return (0.6 * p75 + 0.4 * median) >= 132.0

    def _match_template(
        self,
        mask: np.ndarray,
        gray_norm: np.ndarray,
        is_white: bool,
        forbid_pawn: bool = False,
    ) -> Tuple[str, float]:
        """Match normalized foreground mask and grayscale detail against calibrated templates."""
        candidates = [
            sym
            for sym in self.templates
            if sym.isupper() == is_white and not (forbid_pawn and sym.upper() == "P")
        ]
        best_sym = "P" if is_white else "p"
        best_score = -1.0

        for sym in candidates:
            tpl_mask, tpl_grad = self.templates[sym]
            res_m = cv2.matchTemplate(mask.astype(np.float32), tpl_mask, cv2.TM_CCOEFF_NORMED)
            res_g = cv2.matchTemplate(gray_norm.astype(np.float32), tpl_grad, cv2.TM_CCOEFF_NORMED)
            score = 0.45 * float(res_m[0, 0]) + 0.55 * float(res_g[0, 0])
            if score > best_score:
                best_score = score
                best_sym = sym

        conf = max(0.0, min(1.0, (best_score + 1.0) / 2.0 if best_score < 0 else best_score))
        return best_sym, conf

    @staticmethod
    def _classify_by_shape(mask: np.ndarray, is_white: bool) -> Tuple[str, float]:
        """Geometric silhouette fallback when templates are not yet calibrated."""
        binary = (mask > 0.35).astype(np.uint8)
        area_ratio = float(np.mean(binary))
        ys, xs = np.where(binary > 0)
        if len(ys) == 0:
            return ("P" if is_white else "p"), 0.25

        height = int(ys.max() - ys.min() + 1)
        width = int(xs.max() - xs.min() + 1)
        top_slice = binary[ys.min() : ys.min() + max(1, height // 4), :]
        mid_slice = binary[ys.min() + height // 3 : ys.min() + (2 * height) // 3, :]
        top_fill = float(np.mean(top_slice))
        mid_fill = float(np.mean(mid_slice))

        if area_ratio < 0.24 and height < TEMPLATE_SIZE * 0.72:
            piece = "P"
        elif top_fill > mid_fill * 1.12 and width > TEMPLATE_SIZE * 0.48:
            piece = "Q"
        elif abs(width - height) <= 6 and top_fill > 0.30:
            piece = "R"
        elif top_fill < 0.16 and height > TEMPLATE_SIZE * 0.70:
            piece = "K"
        elif mid_fill > 0.28:
            piece = "N"
        else:
            piece = "B"

        return (piece if is_white else piece.lower()), 0.58
