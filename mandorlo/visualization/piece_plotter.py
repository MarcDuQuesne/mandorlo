"""Visualization helpers for plotting detected puzzle pieces."""

import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, cast

import cv2
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from mandorlo.detection.piece_detector import DetectionResult
from mandorlo.types_ import Placement, SolvedPuzzle


@dataclass(frozen=True)
class VideoRenderConfig:
    """Configuration for MP4 rendering via ffmpeg."""

    fps: int = 24
    duration_seconds: float = 4.0
    hold_end_seconds: float = 0.5
    codec: str = "libx264"
    crf: int = 18
    preset: str = "medium"


class SolutionVideoRenderer:
    """Render piece-by-piece transition videos from current to solved positions."""

    def __init__(self, plotter: Optional["PiecePlotter"] = None) -> None:
        self._plotter = plotter or PiecePlotter()

    def build_animation_placements(
        self,
        solved: SolvedPuzzle,
        *,
        progress: float,
        order: list[int] | None = None,
        start_positions: dict[int, tuple[float, float]] | None = None,
        start_rotations: dict[int, float] | None = None,
    ) -> dict[int, Placement]:
        """Interpolate placements at a normalized timeline progress in [0, 1]."""
        if progress < 0.0 or progress > 1.0:
            raise ValueError("progress must be in [0.0, 1.0]")

        piece_ids = order or sorted(solved.placements.keys())
        if not piece_ids:
            return {}

        starts = start_positions or self._default_start_positions(solved)
        start_rots = start_rotations or {
            pid: float(solved.pieces[pid].rotation_deg)
            for pid in piece_ids
            if pid in solved.pieces
        }

        n = len(piece_ids)
        segment = 1.0 / n
        interpolated: dict[int, Placement] = {}

        for idx, piece_id in enumerate(piece_ids):
            target = solved.placements.get(piece_id)
            if target is None:
                continue

            sx, sy = starts.get(piece_id, (target.x, target.y))
            sr = start_rots.get(piece_id, 0.0)

            t_start = idx * segment
            t_end = t_start + segment
            local_t = self._normalize_local_progress(progress, t_start, t_end)

            x = sx + ((target.x - sx) * local_t)
            y = sy + ((target.y - sy) * local_t)
            rot = sr + ((target.rotation_deg - sr) * local_t)

            interpolated[piece_id] = Placement(
                piece_id=piece_id,
                x=x,
                y=y,
                rotation_deg=rot,
            )

        return interpolated

    def render_solution_video(
        self,
        image: NDArray[np.uint8],
        solved: SolvedPuzzle,
        output_path: str | Path,
        *,
        rows: int,
        cols: int,
        config: VideoRenderConfig | None = None,
        draw_piece_ids: bool = True,
        background_color: tuple[int, int, int] = (255, 255, 255),
        start_positions: dict[int, tuple[float, float]] | None = None,
    ) -> Path:
        """Render an MP4 showing each piece moving to solved placement in order."""
        cfg = config or VideoRenderConfig()
        if cfg.fps <= 0:
            raise ValueError("fps must be > 0")
        if cfg.duration_seconds <= 0:
            raise ValueError("duration_seconds must be > 0")
        if cfg.hold_end_seconds < 0:
            raise ValueError("hold_end_seconds must be >= 0")

        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin is None:
            raise RuntimeError("ffmpeg not found in PATH")

        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)

        frame_count = max(2, int(round(cfg.fps * cfg.duration_seconds)))
        hold_frames = max(0, int(round(cfg.fps * cfg.hold_end_seconds)))
        piece_order = sorted(solved.placements.keys())

        with tempfile.TemporaryDirectory(prefix="mandorlo-video-") as tmp_dir:
            tmp_path = Path(tmp_dir)
            frame_index = 0

            for i in range(frame_count):
                progress = i / (frame_count - 1)
                placements = self.build_animation_placements(
                    solved,
                    progress=progress,
                    order=piece_order,
                    start_positions=start_positions,
                )
                frame_solved = SolvedPuzzle(
                    pieces=solved.pieces,
                    placements=placements,
                    edge_matches=solved.edge_matches,
                    metadata=solved.metadata,
                )

                frame_rgb = self._plotter.render_solution_canvas(
                    image,
                    frame_solved,
                    rows=rows,
                    cols=cols,
                    draw_piece_ids=draw_piece_ids,
                    background_color=background_color,
                )
                frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
                frame_file = tmp_path / f"frame_{frame_index:05d}.png"
                if not cv2.imwrite(str(frame_file), frame_bgr):
                    raise RuntimeError(f"Could not write frame: {frame_file}")
                frame_index += 1

            if hold_frames > 0 and frame_index > 0:
                last_frame = tmp_path / f"frame_{frame_index - 1:05d}.png"
                last_img = cv2.imread(str(last_frame), cv2.IMREAD_COLOR)
                if last_img is None:
                    raise RuntimeError("Could not read last frame for hold segment")
                for _ in range(hold_frames):
                    frame_file = tmp_path / f"frame_{frame_index:05d}.png"
                    if not cv2.imwrite(str(frame_file), last_img):
                        raise RuntimeError(f"Could not write frame: {frame_file}")
                    frame_index += 1

            cmd = [
                ffmpeg_bin,
                "-y",
                "-framerate",
                str(cfg.fps),
                "-i",
                str(tmp_path / "frame_%05d.png"),
                "-vf",
                "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                "-c:v",
                cfg.codec,
                "-preset",
                cfg.preset,
                "-crf",
                str(cfg.crf),
                "-pix_fmt",
                "yuv420p",
                str(output),
            ]
            try:
                subprocess.run(cmd, check=True, capture_output=True, text=True)
            except subprocess.CalledProcessError as exc:
                msg = exc.stderr.strip() if exc.stderr else str(exc)
                raise RuntimeError(f"ffmpeg failed: {msg}") from exc

        return output

    @staticmethod
    def _normalize_local_progress(
        progress: float, t_start: float, t_end: float
    ) -> float:
        if progress <= t_start:
            return 0.0
        if progress >= t_end:
            return 1.0
        return (progress - t_start) / (t_end - t_start)

    @staticmethod
    def _default_start_positions(
        solved: SolvedPuzzle,
    ) -> dict[int, tuple[float, float]]:
        starts: dict[int, tuple[float, float]] = {}
        for piece_id, piece in solved.pieces.items():
            x, y, w, h = piece.bounding_box
            starts[piece_id] = (x + (w / 2.0), y + (h / 2.0))
        return starts


class PiecePlotter:
    """Renders piece detection overlays for notebook and debugging usage."""

    def render_solution_canvas(
        self,
        image: NDArray[np.uint8],
        solved: SolvedPuzzle,
        *,
        rows: int,
        cols: int,
        draw_piece_ids: bool = True,
        background_color: tuple[int, int, int] = (255, 255, 255),
        colorize_pieces: bool = True,
        piece_color_alpha: float = 0.45,
    ) -> NDArray[np.uint8]:
        """Render a solved puzzle layout on a clean canvas.

        Args:
            image: Source image that pieces were detected from.
            solved: SolvedPuzzle with ``pieces`` and ``placements``.
            rows: Number of grid rows in solution layout.
            cols: Number of grid columns in solution layout.
            draw_piece_ids: Whether to draw piece IDs at placement centers.
            background_color: RGB color for the output canvas.
            colorize_pieces: Whether to tint each piece with a unique tab20 color.
            piece_color_alpha: Blend strength for per-piece tinting in [0, 1].

        Returns:
            RGB image with piece patches composited at solution positions.
        """
        if rows <= 0 or cols <= 0:
            raise ValueError("rows and cols must be > 0")
        if piece_color_alpha < 0.0 or piece_color_alpha > 1.0:
            raise ValueError("piece_color_alpha must be in [0.0, 1.0]")

        source_rgb = self._to_rgb(image)
        canvas_h, canvas_w = source_rgb.shape[:2]

        if not solved.pieces or not solved.placements:
            return np.full((canvas_h, canvas_w, 3), background_color, dtype=np.uint8)

        canvas = np.full((canvas_h, canvas_w, 3), background_color, dtype=np.uint8)

        piece_ids = sorted(pid for pid in solved.placements if pid in solved.pieces)
        cmap = plt.get_cmap("tab20", max(len(piece_ids), 1))
        color_by_piece: dict[int, tuple[int, int, int]] = {}
        for idx, piece_id in enumerate(piece_ids):
            r, g, b, _ = cmap(idx)
            color_by_piece[piece_id] = (int(r * 255), int(g * 255), int(b * 255))

        for piece_id in piece_ids:
            placement = solved.placements[piece_id]
            piece = solved.pieces[piece_id]

            x, y, w, h = piece.bounding_box
            patch = source_rgb[y : y + h, x : x + w].copy()

            local_contour = piece.contour.copy()
            local_contour[:, 0, 0] -= x
            local_contour[:, 0, 1] -= y

            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.drawContours(mask, [local_contour], -1, 255, thickness=cv2.FILLED)

            rot_patch, rot_mask = self._rotate_patch_with_mask(
                patch,
                mask,
                placement.rotation_deg,
            )

            if colorize_pieces and piece_color_alpha > 0.0:
                piece_color = color_by_piece[piece_id]
                color_layer = np.full_like(rot_patch, piece_color, dtype=np.uint8)
                rot_patch = cast(
                    NDArray[np.uint8],
                    cv2.addWeighted(
                        rot_patch,
                        1.0 - piece_color_alpha,
                        color_layer,
                        piece_color_alpha,
                        0,
                    ),
                )

            cx = int(round(placement.x))
            cy = int(round(placement.y))

            ph, pw = rot_mask.shape[:2]
            left = cx - (pw // 2)
            top = cy - (ph // 2)
            right = left + pw
            bottom = top + ph

            dst_x0 = max(0, left)
            dst_y0 = max(0, top)
            dst_x1 = min(canvas_w, right)
            dst_y1 = min(canvas_h, bottom)
            if dst_x0 >= dst_x1 or dst_y0 >= dst_y1:
                continue

            src_x0 = dst_x0 - left
            src_y0 = dst_y0 - top
            src_x1 = src_x0 + (dst_x1 - dst_x0)
            src_y1 = src_y0 + (dst_y1 - dst_y0)

            roi = canvas[dst_y0:dst_y1, dst_x0:dst_x1]
            patch_roi = rot_patch[src_y0:src_y1, src_x0:src_x1]
            mask_roi = rot_mask[src_y0:src_y1, src_x0:src_x1] > 0
            roi[mask_roi] = patch_roi[mask_roi]

            if draw_piece_ids and 0 <= cx < canvas_w and 0 <= cy < canvas_h:
                cv2.putText(
                    canvas,
                    str(piece_id),
                    (cx - 12, cy + 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (255, 255, 255),
                    4,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    canvas,
                    str(piece_id),
                    (cx - 12, cy + 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 0, 0),
                    2,
                    cv2.LINE_AA,
                )

        return canvas

    def render_detection(
        self,
        image: NDArray[np.uint8],
        detection: DetectionResult,
        *,
        fill_alpha: float = 0.35,
        show_contours: bool = True,
        show_corners: bool = True,
        show_corner_indices: bool = True,
        show_bounding_boxes: bool = False,
        show_edge_names: bool = False,
    ) -> NDArray[np.uint8]:
        """Render a visualization overlay for detected pieces.

        Returns an RGB image suitable for matplotlib.
        """
        if fill_alpha < 0.0 or fill_alpha > 1.0:
            raise ValueError("fill_alpha must be in [0.0, 1.0]")

        canvas = self._to_rgb(image)
        fill_overlay = canvas.copy()
        image_h, image_w = canvas.shape[:2]
        min_dim = max(1, min(image_h, image_w))

        # Scale text to image size so labels remain readable across resolutions.
        piece_id_font_scale = max(0.5, min(1.8, min_dim / 700.0))
        piece_id_thickness = max(1, int(round(piece_id_font_scale * 2)))
        piece_id_outline = max(piece_id_thickness + 1, piece_id_thickness * 2)

        edge_name_font_scale = max(0.45, min(1.4, min_dim / 1000.0))
        edge_name_thickness = max(1, int(round(edge_name_font_scale * 2)))
        edge_name_outline = max(edge_name_thickness + 1, edge_name_thickness * 2)
        edge_name_offset = max(12, int(round(min_dim * 0.03)))

        cmap = plt.get_cmap("tab20", max(len(detection.pieces), 1))

        for idx, piece in enumerate(detection.pieces):
            r, g, b, _ = cmap(idx)
            color_rgb = (int(r * 255), int(g * 255), int(b * 255))

            if fill_alpha > 0.0:
                cv2.drawContours(
                    fill_overlay,
                    [piece.contour],
                    -1,
                    color_rgb,
                    thickness=cv2.FILLED,
                )

            if show_contours:
                cv2.drawContours(canvas, [piece.contour], -1, color_rgb, 3)

            # Place piece ID at contour centroid; fall back to bounding-box center
            moments = cv2.moments(piece.contour)
            if moments["m00"] != 0:
                cx = int(moments["m10"] / moments["m00"])
                cy = int(moments["m01"] / moments["m00"])
            else:
                x, y, w, h = piece.bounding_box
                cx = x + (w // 2)
                cy = y + (h // 2)

            piece_text = str(piece.id)
            (piece_text_w, piece_text_h), piece_baseline = cv2.getTextSize(
                piece_text,
                cv2.FONT_HERSHEY_SIMPLEX,
                piece_id_font_scale,
                piece_id_thickness,
            )
            piece_text_org = (
                int(cx - (piece_text_w / 2)),
                int(cy + (piece_text_h / 2) - piece_baseline),
            )
            cv2.putText(
                canvas,
                piece_text,
                piece_text_org,
                cv2.FONT_HERSHEY_SIMPLEX,
                piece_id_font_scale,
                (0, 0, 0),
                piece_id_outline,
                cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                piece_text,
                piece_text_org,
                cv2.FONT_HERSHEY_SIMPLEX,
                piece_id_font_scale,
                (255, 255, 255),
                piece_id_thickness,
                cv2.LINE_AA,
            )

            if show_corners and piece.corners is not None:
                for corner_idx, (cx, cy) in enumerate(piece.corners):
                    cv2.circle(canvas, (int(cx), int(cy)), 10, (0, 0, 0), 5)
                    cv2.circle(canvas, (int(cx), int(cy)), 10, color_rgb, -1)
                    if show_corner_indices:
                        cv2.putText(
                            canvas,
                            str(corner_idx),
                            (int(cx) + 4, int(cy) - 4),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.4,
                            color_rgb,
                            1,
                            cv2.LINE_AA,
                        )

            if (
                show_edge_names
                and piece.corners is not None
                and len(piece.corners) >= 4
            ):
                edge_names = ["top", "right", "bottom", "left"]
                corners = piece.corners
                cx_f = float(np.mean(corners[:, 0]))
                cy_f = float(np.mean(corners[:, 1]))
                for edge_idx, edge_name in enumerate(edge_names):
                    pt_a = corners[edge_idx % 4]
                    pt_b = corners[(edge_idx + 1) % 4]
                    mx = (float(pt_a[0]) + float(pt_b[0])) / 2.0
                    my = (float(pt_a[1]) + float(pt_b[1])) / 2.0
                    dx = mx - cx_f
                    dy = my - cy_f
                    dist = (dx**2 + dy**2) ** 0.5 or 1.0
                    lx = int(round(mx + (dx / dist) * edge_name_offset))
                    ly = int(round(my + (dy / dist) * edge_name_offset))
                    cv2.putText(
                        canvas,
                        edge_name,
                        (lx, ly),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        edge_name_font_scale,
                        (0, 0, 0),
                        edge_name_outline,
                        cv2.LINE_AA,
                    )
                    cv2.putText(
                        canvas,
                        edge_name,
                        (lx, ly),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        edge_name_font_scale,
                        color_rgb,
                        edge_name_thickness,
                        cv2.LINE_AA,
                    )

        if fill_alpha > 0.0:
            canvas = cast(
                NDArray[np.uint8],
                cv2.addWeighted(fill_overlay, fill_alpha, canvas, 1 - fill_alpha, 0),
            )

        if show_bounding_boxes:
            for x, y, w, h in detection.bounding_boxes:
                cv2.rectangle(canvas, (x, y), (x + w, y + h), (255, 0, 0), 2)

        return canvas

    @staticmethod
    def _to_rgb(image: NDArray[np.uint8]) -> NDArray[np.uint8]:
        """Convert grayscale/BGR inputs to RGB."""
        if image.ndim == 2:
            return cast(NDArray[np.uint8], cv2.cvtColor(image, cv2.COLOR_GRAY2RGB))
        if image.ndim == 3 and image.shape[2] == 3:
            return cast(NDArray[np.uint8], cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        raise ValueError("Expected 2D grayscale or 3-channel image")

    @staticmethod
    def _rotate_patch_with_mask(
        patch: NDArray[np.uint8],
        mask: NDArray[np.uint8],
        angle_deg: float,
    ) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
        """Rotate patch+mask around center and keep full extents."""
        h, w = mask.shape
        center = (w / 2.0, h / 2.0)
        matrix = cv2.getRotationMatrix2D(center, angle_deg, 1.0)

        cos = abs(matrix[0, 0])
        sin = abs(matrix[0, 1])
        new_w = int((h * sin) + (w * cos))
        new_h = int((h * cos) + (w * sin))

        matrix[0, 2] += (new_w / 2) - center[0]
        matrix[1, 2] += (new_h / 2) - center[1]

        rot_patch = cv2.warpAffine(
            patch,
            matrix,
            (new_w, new_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
        rot_mask = cv2.warpAffine(
            mask,
            matrix,
            (new_w, new_h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        return cast(NDArray[np.uint8], rot_patch), cast(NDArray[np.uint8], rot_mask)
