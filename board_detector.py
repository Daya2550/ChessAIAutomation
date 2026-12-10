"""Visual chessboard detection, square slicing, and orientation inference."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image


@dataclass
class BoardRegion:
    """Pixel bounding box of the detected 8x8 chessboard in the screenshot."""

    x: int
    y: int
    width: int
    height: int

    @property
    def square_width(self) -> float:
        return self.width / 8.0

    @property
    def square_height(self) -> float:
        return self.height / 8.0

    def grid_square_center(self, row: int, col: int) -> Tuple[int, int]:
        """Return viewport (x, y) pixel center for visual grid (row 0..7, col 0..7)."""
        cx = int(round(self.x + (col + 0.5) * self.square_width))
        cy = int(round(self.y + (row + 0.5) * self.square_height))
        return cx, cy

    def chess_square_center(self, square_name: str, orientation: str = "white") -> Tuple[int, int]:
        """Convert algebraic square (e.g. 'e4') to viewport (x, y) pixel center."""
        file_idx = "abcdefgh".index(square_name[0].lower())
        rank_idx = int(square_name[1]) - 1  # 0 for rank '1', 7 for rank '8'
        if orientation == "white":
            row = 7 - rank_idx
            col = file_idx
        else:
            row = rank_idx
            col = 7 - file_idx
        return self.grid_square_center(row, col)


def to_rgb_array(image: Image.Image | np.ndarray) -> np.ndarray:
    """Normalize PIL Image or NumPy array into an HxWx3 uint8 RGB array."""
    if isinstance(image, Image.Image):
        return np.array(image.convert("RGB"), dtype=np.uint8)
    arr = np.asarray(image)
    if arr.ndim == 2:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    if arr.shape[2] == 4:
        return arr[:, :, :3].copy()
    return arr.copy()


class BoardDetector:
    """Detects an 8x8 chessboard in screenshots and slices it into 64 squares."""

    def __init__(self, min_board_size: int = 160) -> None:
        self.min_board_size = min_board_size

    def detect_board(
        self,
        image: Image.Image | np.ndarray,
        hint: Optional[BoardRegion] = None,
    ) -> Optional[BoardRegion]:
        """Locate the 8x8 chessboard bounding box in the given screenshot."""
        rgb = to_rgb_array(image)
        h_img, w_img = rgb.shape[:2]

        if hint is not None and self._is_valid_checkerboard(rgb, hint):
            return hint

        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

        # Method 1: Contour-based square detection on Canny edges
        edges = cv2.Canny(gray, 40, 140)
        kernel = np.ones((3, 3), np.uint8)
        dilated = cv2.dilate(edges, kernel, iterations=1)
        contours, _ = cv2.findContours(dilated, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

        candidates: List[Tuple[int, BoardRegion]] = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if w < self.min_board_size or h < self.min_board_size:
                continue
            if w > w_img * 0.98 and h > h_img * 0.98:
                continue
            aspect = abs(w - h) / max(w, h)
            if aspect > 0.08:
                continue
            region = BoardRegion(x=x, y=y, width=w, height=h)
            if self._is_valid_checkerboard(rgb, region):
                candidates.append((w * h, region))

        if candidates:
            candidates.sort(key=lambda item: item[0], reverse=True)
            return candidates[0][1]

        # Method 2: 8x8 periodic grid-line matching (immune to missing outer borders & UI bars)
        region = self._detect_via_periodic_grid(gray, rgb)
        if region is not None:
            return region

        return None

    def _is_valid_checkerboard(self, rgb: np.ndarray, region: BoardRegion) -> bool:
        """Verify that the region exhibits an 8x8 alternating light/dark pattern."""
        h_img, w_img = rgb.shape[:2]
        if (
            region.x < 0
            or region.y < 0
            or region.x + region.width > w_img
            or region.y + region.height > h_img
            or region.width < self.min_board_size
            or region.height < self.min_board_size
        ):
            return False

        crop = cv2.cvtColor(
            rgb[region.y : region.y + region.height, region.x : region.x + region.width],
            cv2.COLOR_RGB2GRAY,
        )
        sq_w = region.width / 8.0
        sq_h = region.height / 8.0

        even_vals: List[float] = []
        odd_vals: List[float] = []
        for r in range(8):
            for c in range(8):
                # Sample top-left corner of each square (less occluded by pieces)
                sx = int(c * sq_w + 2)
                sy = int(r * sq_h + 2)
                ex = min(int(c * sq_w + max(4, sq_w * 0.22)), crop.shape[1])
                ey = min(int(r * sq_h + max(4, sq_h * 0.22)), crop.shape[0])
                patch = crop[sy:ey, sx:ex]
                if patch.size == 0:
                    continue
                val = float(np.median(patch))
                if (r + c) % 2 == 0:
                    even_vals.append(val)
                else:
                    odd_vals.append(val)

        if not even_vals or not odd_vals:
            return False
        diff = abs(float(np.mean(even_vals)) - float(np.mean(odd_vals)))
        return diff >= 12.0

    def _detect_via_periodic_grid(
        self, gray: np.ndarray, rgb: np.ndarray
    ) -> Optional[BoardRegion]:
        """Find the 8x8 chessboard by matching 9 evenly-spaced Sobel grid lines."""
        h_img, w_img = gray.shape[:2]
        gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
        gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))

        # Smooth slightly to tolerate +/-1px anti-aliasing
        col_proj = np.convolve(gx.mean(axis=0), np.ones(3) / 3.0, mode="same")
        row_proj = np.convolve(gy.mean(axis=1), np.ones(3) / 3.0, mode="same")

        min_side = max(self.min_board_size, 160)
        max_side = min(w_img, h_img)

        best_score = -1.0
        best_region: Optional[BoardRegion] = None

        # Coarse-to-fine search over square size s (total side = 8*s)
        for side in range(min_side, max_side + 1, 8):
            sq = side / 8.0
            offsets = np.round(np.arange(9) * sq).astype(int)
            # Evaluate valid x0 and y0
            max_x0 = w_img - offsets[-1] - 1
            max_y0 = h_img - offsets[-1] - 1
            if max_x0 <= 0 or max_y0 <= 0:
                continue

            x_scores = np.sum(col_proj[np.arange(0, max_x0, 2)[:, None] + offsets[None, :]], axis=1)
            y_scores = np.sum(row_proj[np.arange(0, max_y0, 2)[:, None] + offsets[None, :]], axis=1)

            best_x = int(np.argmax(x_scores) * 2)
            best_y = int(np.argmax(y_scores) * 2)
            score = float(x_scores.max() + y_scores.max())
            if score > best_score:
                cand = BoardRegion(x=best_x, y=best_y, width=side, height=side)
                if self._is_valid_checkerboard(rgb, cand):
                    best_score = score
                    best_region = cand

        if best_region is None:
            return None

        # Fine-tune +/- 8px around best_region
        fine_best_score = best_score
        fine_region = best_region
        for side in range(max(min_side, best_region.width - 8), min(max_side, best_region.width + 9)):
            sq = side / 8.0
            offsets = np.round(np.arange(9) * sq).astype(int)
            for dx in range(-6, 7):
                x0 = best_region.x + dx
                if x0 < 0 or x0 + offsets[-1] >= w_img:
                    continue
                xs = float(np.sum(col_proj[x0 + offsets]))
                for dy in range(-6, 7):
                    y0 = best_region.y + dy
                    if y0 < 0 or y0 + offsets[-1] >= h_img:
                        continue
                    sc = xs + float(np.sum(row_proj[y0 + offsets]))
                    if sc > fine_best_score:
                        cand = BoardRegion(x=x0, y=y0, width=side, height=side)
                        if self._is_valid_checkerboard(rgb, cand):
                            fine_best_score = sc
                            fine_region = cand

        return fine_region

    def extract_squares(
        self,
        image: Image.Image | np.ndarray,
        region: BoardRegion,
    ) -> List[List[np.ndarray]]:
        """Slice the detected board into an 8x8 matrix of RGB square images."""
        rgb = to_rgb_array(image)
        board_crop = rgb[
            region.y : region.y + region.height,
            region.x : region.x + region.width,
        ]
        sq_h = region.height / 8.0
        sq_w = region.width / 8.0

        squares: List[List[np.ndarray]] = []
        for r in range(8):
            row_imgs: List[np.ndarray] = []
            y1 = int(round(r * sq_h))
            y2 = int(round((r + 1) * sq_h))
            for c in range(8):
                x1 = int(round(c * sq_w))
                x2 = int(round((c + 1) * sq_w))
                row_imgs.append(board_crop[y1:y2, x1:x2].copy())
            squares.append(row_imgs)
        return squares

    @staticmethod
    def detect_orientation(matrix: List[List[Optional[str]]], fallback: str = "white") -> str:
        """Infer board orientation ('white' or 'black') from piece distribution."""
        top_white = 0
        top_black = 0
        bot_white = 0
        bot_black = 0

        for r in range(2):
            for c in range(8):
                p = matrix[r][c]
                if p:
                    if p.isupper():
                        top_white += 1
                    else:
                        top_black += 1

        for r in range(6, 8):
            for c in range(8):
                p = matrix[r][c]
                if p:
                    if p.isupper():
                        bot_white += 1
                    else:
                        bot_black += 1

        white_score = (bot_white + top_black) - (top_white + bot_black)
        if white_score > 0:
            return "white"
        if white_score < 0:
            return "black"
        return fallback
