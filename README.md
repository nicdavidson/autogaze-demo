# AutoGaze Demo

Smart motion detection POC inspired by [Google's AutoGaze](https://autogaze.github.io/) research. Motion-gated YOLO inference — only runs the detection model on frames where something actually changed.

## Quick Start

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Against an RTSP camera (e.g. Reolink E1 Outdoor)
python scripts/detect.py --rtsp "rtsp://admin:pass@CAM_IP:554/h264Preview_01_sub"

# Against a video file
python scripts/detect.py --video /path/to/clip.mp4
```

## How It Works

1. Pull frames from RTSP stream or video file
2. Frame differencing detects motion (cheap — just pixel math)
3. Only frames with meaningful motion get passed to YOLOv8-nano for person detection
4. Annotated captures saved to `captures/`
5. Stats compare naive (every frame) vs smart (motion-gated) compute cost

## Why This Matters

Security cameras generate mostly static footage. Processing every frame with a neural network wastes compute. Motion-gating skips 80-95% of frames with zero detection loss — critical for running on edge hardware like a Pi Zero.
