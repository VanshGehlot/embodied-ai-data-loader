"""Quick tour of a sample clip.

    python examples/quickstart.py path/to/electrical-bench-assembly
"""
import sys

from embodied_ai_data import load_clip

clip = load_clip(sys.argv[1])
print(clip)
print(f"{clip.n_frames} frames at {clip.fps} fps, {len(clip.accel)} accel samples")
if clip.baseline_m:
    print(f"stereo baseline: {clip.baseline_m * 1000:.1f} mm")

mid = clip.n_frames // 2
print("IMU nearest to the middle frame:\n", clip.imu_at_frame(mid))

seg = clip.segment_at(clip.frames.t_s.iloc[mid])
if seg:
    print(f"at t={clip.frames.t_s.iloc[mid]:.1f}s: {seg.action} ({seg.label}), hands={seg.hands}")

# Per-frame labels, ready to join with your own frame features
print(clip.frame_labels().action.value_counts())

# Optional: read the stereo preview and split it into left and right eyes
video = clip.video_path()
if video:
    import cv2  # pip install "embodied-ai-data[video]"
    from embodied_ai_data import split_stereo

    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, mid)
    ok, frame = cap.read()
    if ok:
        left, right = split_stereo(frame)
        print("left eye", left.shape, "right eye", right.shape)
