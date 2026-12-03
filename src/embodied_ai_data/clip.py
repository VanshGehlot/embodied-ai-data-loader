"""Clip loader for the Embodied AI Labs sample format (schema ead-annotations/1.0)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

G = 9.80665  # accelerometer is stored in g


@dataclass(frozen=True)
class Segment:
    """One labelled action segment."""

    id: int
    start_s: float
    end_s: float
    start_frame: int
    end_frame: int
    action: str
    label: str
    objects: list[str]
    hands: str
    bimanual: bool
    phase: str

    def contains(self, t_s: float) -> bool:
        return self.start_s <= t_s < self.end_s


@dataclass
class Clip:
    """A loaded sample clip. Every timestamp shares one hardware clock (``pts_us``)."""

    path: Path
    metadata: dict
    frames: pd.DataFrame
    imu: pd.DataFrame
    mag: pd.DataFrame | None
    calibration: dict | None
    segments: list[Segment] = field(default_factory=list)

    # ---- basic facts -------------------------------------------------------
    @property
    def clip_id(self) -> str:
        return self.metadata.get("clip_id", self.path.name)

    @property
    def fps(self) -> float:
        """Frame rate, from frame count and duration (30 fps for these samples)."""
        v = self.metadata.get("video", {})
        if v.get("frame_count") and v.get("duration_s"):
            return round(v["frame_count"] / v["duration_s"], 3)
        return 30.0

    @property
    def n_frames(self) -> int:
        return len(self.frames)

    @property
    def accel(self) -> pd.DataFrame:
        """Accelerometer rows with x, y, z converted to m/s^2."""
        a = self.imu[self.imu.sensor == "accel"].copy()
        a[["x", "y", "z"]] *= G
        a["units"] = "m/s^2"
        return a.reset_index(drop=True)

    @property
    def gyro(self) -> pd.DataFrame:
        """Gyroscope rows with x, y, z converted to rad/s."""
        g = self.imu[self.imu.sensor == "gyro"].copy()
        g[["x", "y", "z"]] = np.deg2rad(g[["x", "y", "z"]])
        g["units"] = "rad/s"
        return g.reset_index(drop=True)

    @property
    def baseline_m(self) -> float | None:
        """Stereo baseline in metres, from the cam0 -> cam1 transform."""
        if not self.calibration or "cam1" not in self.calibration:
            return None
        t = np.asarray(self.calibration["cam1"]["T_cn_cnm1"], dtype=float)[:3, 3]
        return float(np.linalg.norm(t))

    def intrinsics(self, cam: str = "cam0") -> np.ndarray | None:
        """3x3 camera matrix K for ``cam0`` (left) or ``cam1`` (right)."""
        if not self.calibration or cam not in self.calibration:
            return None
        fx, fy, cx, cy = self.calibration[cam]["intrinsics"]
        return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=float)

    # ---- alignment ---------------------------------------------------------
    def frame_pts_us(self, frame: int, eye: str = "left") -> int:
        """Hardware timestamp (microseconds) of a frame's exposure."""
        if not 0 <= frame < self.n_frames:
            raise IndexError(f"frame {frame} outside 0..{self.n_frames - 1}")
        return int(self.frames.loc[frame, f"{eye}_pts_us"])

    def imu_at_frame(self, frame: int, sensor: str = "accel") -> pd.Series:
        """IMU sample (raw units) nearest in time to a frame's left-eye exposure."""
        t = self.frame_pts_us(frame)
        rows = self.imu[self.imu.sensor == sensor]
        return rows.iloc[int((rows.pts_us - t).abs().argmin())]

    def imu_window(self, start_s: float, end_s: float, sensor: str | None = None) -> pd.DataFrame:
        """All IMU rows with ``start_s <= t_s < end_s`` (optionally one sensor)."""
        m = (self.imu.t_s >= start_s) & (self.imu.t_s < end_s)
        if sensor:
            m &= self.imu.sensor == sensor
        return self.imu[m].reset_index(drop=True)

    def segment_at(self, t_s: float) -> Segment | None:
        """The action segment active at time ``t_s`` (seconds from clip start)."""
        return next((s for s in self.segments if s.contains(t_s)), None)

    def frame_labels(self) -> pd.DataFrame:
        """One row per frame with the active segment's action, phase and hands."""
        out = self.frames[["clip_frame", "t_s"]].copy()
        out["action"] = out["phase"] = out["hands"] = None
        for s in self.segments:
            m = (out.clip_frame >= s.start_frame) & (out.clip_frame <= s.end_frame)
            out.loc[m, ["action", "phase", "hands"]] = [s.action, s.phase, s.hands]
        return out

    def video_path(self, size: str = "2560x800") -> Path | None:
        """Path to the side-by-side stereo preview MP4, if it is in the folder."""
        p = self.path / f"{self.clip_id}_stereo_{size}.mp4"
        return p if p.exists() else None

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"Clip({self.clip_id!r}, frames={self.n_frames}, imu_rows={len(self.imu)}, "
            f"segments={len(self.segments)}, baseline_m={self.baseline_m})"
        )


def split_stereo(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split a side-by-side stereo frame (H x 2W x C) into (left, right)."""
    w = frame.shape[1] // 2
    return frame[:, :w], frame[:, w:]


def load_clip(path: str | Path) -> Clip:
    """Load a clip folder (as unzipped from ``<clip>_data.zip``)."""
    p = Path(path)
    if not p.is_dir():
        raise FileNotFoundError(f"No clip folder at {p}")
    metadata = json.loads((p / "metadata.json").read_text()) if (p / "metadata.json").exists() else {}
    frames = pd.read_csv(p / "frames.csv")
    imu = pd.read_csv(p / "imu.csv")
    mag = pd.read_csv(p / "mag.csv") if (p / "mag.csv").exists() else None
    calibration = yaml.safe_load((p / "calibration.yaml").read_text()) if (p / "calibration.yaml").exists() else None
    segments: list[Segment] = []
    ann = p / "annotations.json"
    if ann.exists():
        data = json.loads(ann.read_text())
        segments = [Segment(**{k: s[k] for k in Segment.__dataclass_fields__}) for s in data.get("segments", [])]
    return Clip(p, metadata, frames, imu, mag, calibration, segments)
