# embodied-ai-data

Load [Embodied AI Labs](https://www.embodiedaidata.com) robotics data samples in Python: side-by-side stereo egocentric video, a 500 Hz IMU and a magnetometer on one hardware clock, Kalibr camera and IMU calibration, and frame-timed action labels.

The samples are real work recorded with a head-mounted stereo rig: engine rebuilds, electrical assembly, embroidery, metalwork, kitchens, farm planting and more. Download them free from [Hugging Face](https://huggingface.co/datasets/Embodied-AI-Data/stereo-egocentric-robotics-samples) or the [samples page](https://www.embodiedaidata.com/stereo), no sign-up needed.

```bash
pip install git+https://github.com/VanshGehlot/embodied-ai-data-loader
```

```python
from embodied_ai_data import load_clip

clip = load_clip("electrical-bench-assembly")   # a clip folder (see below)
clip.n_frames, clip.fps                         # 1800, 30.0
clip.baseline_m                                 # 0.0601 (stereo baseline from calibration)
clip.imu_at_frame(900)                          # IMU sample nearest to frame 900's exposure
clip.segment_at(12.0)                           # action segment active at t = 12 s
clip.frame_labels()                             # one row per frame: action, phase, hands
clip.accel, clip.gyro                           # SI units (m/s², rad/s)
clip.intrinsics("cam0")                         # 3x3 K for the left eye
```

## Get the samples

All clips are on Hugging Face:

```python
from huggingface_hub import snapshot_download
from embodied_ai_data import load_clip

root = snapshot_download("Embodied-AI-Data/stereo-egocentric-robotics-samples", repo_type="dataset")
clip = load_clip(f"{root}/electrical-bench-assembly")
```

Or download a single clip's `<clip>_data.zip` from the [samples page](https://www.embodiedaidata.com/stereo) and unzip it.

## What is in a clip folder

| File | Contents |
|---|---|
| `<clip>_stereo_2560x800.mp4` | Side-by-side stereo preview (left eye = left half), H.264, 30 fps. Source is 1920×1200 per eye. |
| `frames.csv` | One row per frame: `clip_frame`, `t_s`, `left_pts_us`, `right_pts_us`, `lr_offset_us`, exposure |
| `imu.csv` | Accelerometer (g) and gyroscope (deg/s), about 500 Hz each, `pts_us` on the camera clock |
| `mag.csv` | Magnetometer, raw counts, 100 Hz |
| `calibration.yaml` | Kalibr camchain-imu: intrinsics, distortion, cam0 to cam1 and camera to IMU transforms, time offset |
| `annotations.json` / `.csv` | Action segments: start and end time and frame, verb, label, objects, hands, phase |
| `metadata.json` | Capture, sensor, sync, calibration, privacy and license summary |

All timestamps (`pts_us`) come from one hardware clock, so aligning IMU to video is a nearest-timestamp lookup, not a resync. Left and right exposures are typically within 30 µs of each other.

Clips recorded on current headsets include `calibration.yaml`. One older sample predates the format and has `calibration.available: false` in its metadata; `clip.calibration` is then `None`.

## Run the tests on a real clip

```bash
pip install -e ".[test]"
EAD_SAMPLE=path/to/electrical-bench-assembly pytest
```

The tests check frame count, left/right sync, IMU rate and coverage, IMU-to-frame alignment, gravity magnitude, calibration and labels. They pass on all 18 public sample clips.

## Getting more data

These are evaluation samples. For full sessions, more hours of a task or a capture of your own task, see:

- [Egocentric data collection](https://www.embodiedaidata.com/egocentric-data), [stereo egocentric data](https://www.embodiedaidata.com/stereo-data) and [UMI data collection](https://www.embodiedaidata.com/umi-data)
- [Embodied AI datasets](https://www.embodiedaidata.com/datasets) and [pricing](https://www.embodiedaidata.com/pricing)

## License

The code in this repository is MIT licensed. The sample **data** is not: it is provided for evaluation, and commercial use requires a [data license](https://www.embodiedaidata.com/data-license).

## Cite

```bibtex
@misc{embodiedailabs2026samples,
  title        = {Embodied AI Labs Stereo Egocentric Robotics Samples},
  author       = {{Embodied AI Labs}},
  year         = {2026},
  howpublished = {\url{https://huggingface.co/datasets/Embodied-AI-Data/stereo-egocentric-robotics-samples}},
  note         = {Stereo egocentric video, IMU, Kalibr calibration and action labels from real work sites}
}
```
