"""Load Embodied AI Labs robotics data samples in Python.

Each clip folder holds stereo video, IMU and magnetometer data on one hardware
clock, Kalibr calibration and frame-timed action labels:

    from embodied_ai_data import load_clip
    clip = load_clip("electrical-bench-assembly")
    clip.imu_at_frame(600)          # IMU sample nearest to frame 600
    clip.segment_at(12.0)           # action segment active at t = 12 s
    clip.baseline_m                 # stereo baseline from the calibration

Free samples: https://www.embodiedaidata.com/stereo
"""

from .clip import Clip, Segment, load_clip, split_stereo

__all__ = ["Clip", "Segment", "load_clip", "split_stereo"]
__version__ = "0.1.0"
