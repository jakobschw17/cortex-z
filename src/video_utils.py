"""
High-resolution MuJoCo offscreen video rendering, HUD overlays, side-by-side
comparison composer, and publication-grade keyframe filmstrip generator for Cortex-Z.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _load_font(size: int = 18):
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


class ArenaRenderer:
    """Offscreen 3D MuJoCo tracking-camera renderer for G1ArenaEnv."""

    def __init__(
        self,
        mjm: mujoco.MjModel,
        width: int = 640,
        height: int = 480,
        distance: float = 4.2,
        elevation: float = -22.0,
        azimuth: float = 135.0,
    ):
        self.mjm = mjm
        self.width = width
        self.height = height
        self.renderer = mujoco.Renderer(mjm, height=height, width=width)
        self.camera = mujoco.MjvCamera()
        self.camera.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        self.camera.trackbodyid = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.camera.distance = distance
        self.camera.elevation = elevation
        self.camera.azimuth = azimuth

    def render(self, mjd: mujoco.MjData, hud: Optional[Dict[str, str]] = None, banner_color=(20, 28, 42)) -> np.ndarray:
        self.renderer.update_scene(mjd, camera=self.camera)
        frame = self.renderer.render().copy()
        if hud:
            frame = draw_hud(frame, hud, banner_color=banner_color)
        return frame

    def close(self):
        self.renderer.close()


def draw_hud(
    frame: np.ndarray,
    hud: Dict[str, str],
    banner_color: Tuple[int, int, int] = (20, 28, 42),
) -> np.ndarray:
    """Draw a clean top telemetry banner onto an RGB uint8 frame."""
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img, "RGBA")
    w, h = img.size
    bar_h = 54
    draw.rectangle([(0, 0), (w, bar_h)], fill=(*banner_color, 215))

    font_title = _load_font(17)
    font_sub = _load_font(14)

    title = hud.get("title", "")
    status = hud.get("status", "")
    line2 = hud.get("metrics", "")
    if "ALIVE" in status or "OK" in status or "SPRINT" in status:
        status_col = (80, 240, 140)
    elif "DUCK" in status:
        status_col = (255, 205, 65)
    elif "RECOVER" in status:
        status_col = (85, 220, 255)
    else:
        status_col = (255, 95, 85)

    draw.text((12, 6), title, fill=(245, 248, 255), font=font_title)
    if status:
        draw.text((w - 135, 6), status, fill=status_col, font=font_title)
    if line2:
        draw.text((12, 30), line2, fill=(200, 215, 235), font=font_sub)

    return np.asarray(img)


def save_video(frames: Sequence[np.ndarray], path: str | Path, fps: int = 25) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(str(path), list(frames), fps=fps)
    return path


def compose_side_by_side(
    frames_left: Sequence[np.ndarray],
    frames_right: Sequence[np.ndarray],
    path: str | Path,
    fps: int = 25,
) -> Path:
    n = min(len(frames_left), len(frames_right))
    merged = []
    sep = np.full((frames_left[0].shape[0], 4, 3), 240, dtype=np.uint8)
    for i in range(n):
        merged.append(np.concatenate([frames_left[i], sep, frames_right[i]], axis=1))
    return save_video(merged, path, fps=fps)


def save_filmstrip(
    frames: Sequence[np.ndarray],
    path: str | Path,
    n_cols: int = 5,
    title: Optional[str] = None,
) -> Path:
    """Save an evenly spaced keyframe strip PNG for paper/README figures."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    idxs = np.linspace(0, len(frames) - 1, n_cols, dtype=int)
    tiles = [frames[i] for i in idxs]
    strip = np.concatenate(tiles, axis=1)
    if title:
        img = Image.fromarray(strip)
        out = Image.new("RGB", (img.width, img.height + 36), (18, 22, 30))
        out.paste(img, (0, 36))
        draw = ImageDraw.Draw(out)
        draw.text((14, 8), title, fill=(240, 245, 255), font=_load_font(20))
        out.save(path)
    else:
        Image.fromarray(strip).save(path)
    return path
