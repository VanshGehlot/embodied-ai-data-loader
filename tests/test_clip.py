"""Run against a real sample: EAD_SAMPLE=/path/to/clip-folder pytest"""
import os
from pathlib import Path

import numpy as np
import pytest

from embodied_ai_data import load_clip, split_stereo

SAMPLE = os.environ.get("EAD_SAMPLE")
needs_sample = pytest.mark.skipif(not SAMPLE, reason="set EAD_SAMPLE to a clip folder")


@pytest.fixture(scope="module")
def clip():
    return load_clip(Path(SAMPLE))


@needs_sample
def test_frames_and_fps(clip):
    assert clip.n_frames == clip.metadata["video"]["frame_count"]
    assert clip.fps == 30.0


@needs_sample
def test_one_clock(clip):
    # Left and right eyes are hardware synced to well under a millisecond.
    assert clip.frames.lr_offset_us.abs().max() < 1000
    # IMU covers the whole clip on the same clock as the frames.
    assert clip.imu.pts_us.min() <= clip.frames.left_pts_us.iloc[0] + 5_000
    assert clip.imu.pts_us.max() >= clip.frames.left_pts_us.iloc[-1] - 5_000


@needs_sample
def test_imu_rate(clip):
    a = clip.accel
    hz = (len(a) - 1) / ((a.pts_us.iloc[-1] - a.pts_us.iloc[0]) / 1e6)
    assert 450 < hz < 550


@needs_sample
def test_imu_at_frame_is_close(clip):
    mid = clip.n_frames // 2
    row = clip.imu_at_frame(mid)
    assert abs(row.pts_us - clip.frame_pts_us(mid)) < 2_000  # within 2 ms


@needs_sample
def test_gravity_magnitude(clip):
    g = np.linalg.norm(clip.accel[["x", "y", "z"]].to_numpy(), axis=1).mean()
    assert 8.5 < g < 11.0  # m/s^2, head-mounted rig, mostly gravity


@needs_sample
def test_calibration(clip):
    if not clip.metadata["calibration"]["available"]:
        assert clip.calibration is None and clip.baseline_m is None
        return
    assert 0.05 < clip.baseline_m < 0.07
    K = clip.intrinsics("cam0")
    assert K.shape == (3, 3) and K[2, 2] == 1


@needs_sample
def test_segments(clip):
    assert clip.segments and clip.segments[0].start_s == 0.0
    first = clip.segments[0]
    assert clip.segment_at((first.start_s + first.end_s) / 2) is first
    labels = clip.frame_labels()
    assert len(labels) == clip.n_frames and labels.action.notna().mean() > 0.9


def test_split_stereo():
    frame = np.zeros((800, 2560, 3), dtype=np.uint8)
    frame[:, 1280:] = 255
    left, right = split_stereo(frame)
    assert left.shape == right.shape == (800, 1280, 3)
    assert left.max() == 0 and right.min() == 255
