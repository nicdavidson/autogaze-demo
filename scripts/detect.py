#!/usr/bin/env python3
"""
GhostCam AutoGaze Demo — Smart Motion Detection Pipeline

Pulls RTSP stream from a Reolink camera, applies frame-differencing
as a pre-filter (AutoGaze-inspired: only process frames where something
actually changed), then runs YOLO person detection on flagged frames.

Outputs:
  - Annotated frames saved to captures/
  - Side-by-side comparison: naive (every frame) vs smart (changed frames only)
  - Stats on compute savings

Usage:
  python detect.py --rtsp "rtsp://admin:pass@192.168.1.x:554/h264Preview_01_sub"
  python detect.py --video /path/to/test.mp4
  python detect.py --webcam 0
"""

import argparse
import time
import json
import os
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np
from ultralytics import YOLO


# --- Config ---
MOTION_THRESHOLD = 25        # pixel intensity change to count as motion
MOTION_MIN_AREA = 500        # minimum contiguous changed area (pixels)
MOTION_FRAME_PCT = 0.5       # % of frame that must change to trigger detection
CAPTURE_DIR = Path(__file__).parent.parent / "captures"
MODEL_SIZE = "yolov8n"       # nano — smallest, fastest. good for POC.
CONFIDENCE = 0.4             # detection confidence threshold
PERSON_CLASS = 0             # COCO class 0 = person


class SmartDetector:
    """AutoGaze-inspired: detect motion first, run model only when needed."""

    def __init__(self, model_name: str = MODEL_SIZE, device: str = "cpu"):
        print(f"Loading {model_name} on {device}...")
        self.model = YOLO(f"{model_name}.pt")
        self.model.to(device)
        self.device = device
        self.prev_gray = None

        # Stats
        self.total_frames = 0
        self.motion_frames = 0
        self.detection_frames = 0
        self.persons_detected = 0
        self.naive_inference_time = 0.0
        self.smart_inference_time = 0.0

    def has_motion(self, frame: np.ndarray) -> tuple[bool, np.ndarray | None]:
        """Frame differencing — is anything meaningfully different?"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)

        if self.prev_gray is None:
            self.prev_gray = gray
            return True, None  # first frame, always process

        delta = cv2.absdiff(self.prev_gray, gray)
        thresh = cv2.threshold(delta, MOTION_THRESHOLD, 255, cv2.THRESH_BINARY)[1]
        thresh = cv2.dilate(thresh, None, iterations=2)

        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        motion_area = sum(cv2.contourArea(c) for c in contours if cv2.contourArea(c) > MOTION_MIN_AREA)
        frame_area = frame.shape[0] * frame.shape[1]
        motion_pct = (motion_area / frame_area) * 100

        self.prev_gray = gray

        has_motion = motion_pct > MOTION_FRAME_PCT
        return has_motion, thresh

    def detect_persons(self, frame: np.ndarray) -> list[dict]:
        """Run YOLO on a single frame, return person detections."""
        results = self.model(frame, verbose=False, conf=CONFIDENCE)
        persons = []
        for r in results:
            for box in r.boxes:
                if int(box.cls) == PERSON_CLASS:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    persons.append({
                        "bbox": [x1, y1, x2, y2],
                        "confidence": float(box.conf),
                    })
        return persons

    def annotate_frame(self, frame: np.ndarray, persons: list[dict], mode: str = "smart") -> np.ndarray:
        """Draw bounding boxes and label on frame."""
        annotated = frame.copy()
        color = (0, 255, 136) if mode == "smart" else (0, 140, 255)  # green vs orange

        for p in persons:
            x1, y1, x2, y2 = p["bbox"]
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            label = f"Person {p['confidence']:.0%}"
            cv2.putText(annotated, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # Mode label
        cv2.putText(annotated, f"[{mode.upper()}]", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        return annotated

    def process_frame(self, frame: np.ndarray) -> dict:
        """Process one frame with smart detection. Returns results dict."""
        self.total_frames += 1
        result = {
            "frame_num": self.total_frames,
            "has_motion": False,
            "persons": [],
            "skipped": True,
            "smart_ms": 0.0,
            "naive_ms": 0.0,
        }

        # --- Smart path: check motion first ---
        t0 = time.perf_counter()
        has_motion, motion_mask = self.has_motion(frame)
        motion_ms = (time.perf_counter() - t0) * 1000

        if has_motion:
            self.motion_frames += 1
            t1 = time.perf_counter()
            persons = self.detect_persons(frame)
            detect_ms = (time.perf_counter() - t1) * 1000

            result["has_motion"] = True
            result["persons"] = persons
            result["skipped"] = False
            result["smart_ms"] = motion_ms + detect_ms
            self.smart_inference_time += result["smart_ms"]

            if persons:
                self.detection_frames += 1
                self.persons_detected += len(persons)
        else:
            result["smart_ms"] = motion_ms
            self.smart_inference_time += motion_ms

        # --- Naive path: always run detection (for comparison stats) ---
        t2 = time.perf_counter()
        self.detect_persons(frame)  # run but discard — just timing
        naive_ms = (time.perf_counter() - t2) * 1000
        result["naive_ms"] = naive_ms
        self.naive_inference_time += naive_ms

        return result

    def stats(self) -> dict:
        """Return comparison stats."""
        skip_pct = ((self.total_frames - self.motion_frames) / max(self.total_frames, 1)) * 100
        speedup = self.naive_inference_time / max(self.smart_inference_time, 0.001)
        return {
            "total_frames": self.total_frames,
            "motion_frames": self.motion_frames,
            "frames_skipped": self.total_frames - self.motion_frames,
            "skip_percentage": round(skip_pct, 1),
            "detection_frames": self.detection_frames,
            "persons_detected": self.persons_detected,
            "naive_total_ms": round(self.naive_inference_time, 1),
            "smart_total_ms": round(self.smart_inference_time, 1),
            "speedup": round(speedup, 1),
        }


def open_source(args) -> cv2.VideoCapture:
    """Open video source from args."""
    if args.rtsp:
        print(f"Connecting to RTSP: {args.rtsp}")
        cap = cv2.VideoCapture(args.rtsp)
    elif args.video:
        print(f"Opening video: {args.video}")
        cap = cv2.VideoCapture(args.video)
    elif args.webcam is not None:
        print(f"Opening webcam: {args.webcam}")
        cap = cv2.VideoCapture(args.webcam)
    else:
        raise ValueError("Provide --rtsp, --video, or --webcam")

    if not cap.isOpened():
        raise RuntimeError("Failed to open video source")

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    print(f"Source: {w}x{h} @ {fps:.0f}fps")
    return cap


def run(args):
    CAPTURE_DIR.mkdir(parents=True, exist_ok=True)
    detector = SmartDetector(device="cpu")
    cap = open_source(args)

    max_frames = args.max_frames or float("inf")
    save_interval = args.save_every  # save annotated frame every N detections
    saves = 0

    print(f"\nRunning detection (max {args.max_frames or 'unlimited'} frames)...")
    print("Press Ctrl+C to stop\n")

    try:
        while cap.isOpened() and detector.total_frames < max_frames:
            ret, frame = cap.read()
            if not ret:
                break

            result = detector.process_frame(frame)

            # Progress update every 100 frames
            if detector.total_frames % 100 == 0:
                s = detector.stats()
                print(f"  Frame {s['total_frames']}: "
                      f"skipped {s['skip_percentage']:.0f}% | "
                      f"persons: {s['persons_detected']} | "
                      f"speedup: {s['speedup']:.1f}x")

            # Save annotated frames when persons detected
            if result["persons"] and (saves < args.max_saves):
                annotated = detector.annotate_frame(frame, result["persons"], mode="smart")
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                path = CAPTURE_DIR / f"detect_{ts}_{detector.total_frames:06d}.jpg"
                cv2.imwrite(str(path), annotated)
                saves += 1
                print(f"  ** Saved: {path.name} ({len(result['persons'])} person(s), "
                      f"{result['persons'][0]['confidence']:.0%} conf)")

    except KeyboardInterrupt:
        print("\nStopped by user")
    finally:
        cap.release()

    # --- Final stats ---
    stats = detector.stats()
    print("\n" + "=" * 60)
    print("  AutoGaze Demo — Results")
    print("=" * 60)
    print(f"  Total frames processed:   {stats['total_frames']}")
    print(f"  Frames with motion:       {stats['motion_frames']}")
    print(f"  Frames skipped:           {stats['frames_skipped']} ({stats['skip_percentage']}%)")
    print(f"  Frames with persons:      {stats['detection_frames']}")
    print(f"  Total persons detected:   {stats['persons_detected']}")
    print(f"  ")
    print(f"  Naive (every frame):      {stats['naive_total_ms']:.0f}ms total")
    print(f"  Smart (motion-gated):     {stats['smart_total_ms']:.0f}ms total")
    print(f"  Speedup:                  {stats['speedup']}x")
    print(f"  Captures saved:           {saves}")
    print("=" * 60)

    # Save stats to JSON
    stats_path = CAPTURE_DIR / f"stats_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"\nStats saved: {stats_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GhostCam AutoGaze Demo")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--rtsp", help="RTSP URL (e.g. rtsp://admin:pass@ip:554/h264Preview_01_sub)")
    source.add_argument("--video", help="Path to video file")
    source.add_argument("--webcam", type=int, help="Webcam device index")

    parser.add_argument("--max-frames", type=int, default=500, help="Max frames to process (default: 500)")
    parser.add_argument("--max-saves", type=int, default=50, help="Max annotated frames to save (default: 50)")
    parser.add_argument("--save-every", type=int, default=1, help="Save every Nth detection (default: 1)")
    args = parser.parse_args()

    run(args)
