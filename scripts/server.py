#!/usr/bin/env python3
"""
GhostCam — Multi-camera live view with motion-gated detection.

Reads config.json for camera layout and detection classes.
Serves a 2x2 grid with annotated MJPEG streams + live stats.

Usage:
  python scripts/server.py
  python scripts/server.py --port 8085
"""

import argparse
import json
import os
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from dotenv import load_dotenv
from flask import Flask, Response, render_template_string, jsonify

from detect import SmartDetector, auto_device, CAPTURE_DIR, CONFIDENCE

load_dotenv(Path(__file__).parent.parent / ".env")
app = Flask(__name__)

# --- Config ---
CONFIG_PATH = Path(__file__).parent.parent / "config.json"

# Shared state
cam_frames: dict[str, np.ndarray | None] = {}
cam_stats: dict[str, dict] = {}
cam_detectors: dict[str, SmartDetector] = {}
frame_locks: dict[str, threading.Lock] = {}
running = True


def load_config() -> dict:
    with open(CONFIG_PATH) as f:
        return json.load(f)


def get_class_ids(detect_types: list[str], class_map: dict) -> set[int]:
    """Resolve detection type names to COCO class IDs."""
    ids = set()
    for dtype in detect_types:
        ids.update(class_map.get(dtype, []))
    return ids


def get_class_name(class_id: int, class_map: dict) -> str:
    """Reverse lookup: COCO class ID to detection type name."""
    for name, ids in class_map.items():
        if class_id in ids:
            return name
    return "unknown"


COCO_NAMES = {
    0: "person", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck",
    15: "bird", 16: "cat", 17: "dog",
    24: "backpack", 25: "umbrella", 26: "handbag",
}


class MultiClassDetector(SmartDetector):
    """Extends SmartDetector with multi-class filtering and colored annotations."""

    def __init__(self, allowed_classes: set[int], class_colors: dict,
                 class_map: dict, **kwargs):
        super().__init__(**kwargs)
        self.allowed_classes = allowed_classes
        self.class_colors = class_colors
        self.class_map = class_map
        self.detections_by_type: dict[str, int] = {}

    def detect_objects(self, frame: np.ndarray) -> list[dict]:
        """Run YOLO, filter to allowed classes."""
        results = self.model(frame, verbose=False, conf=CONFIDENCE)
        objects = []
        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls)
                if cls_id in self.allowed_classes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    dtype = get_class_name(cls_id, self.class_map)
                    coco_name = COCO_NAMES.get(cls_id, f"class_{cls_id}")
                    objects.append({
                        "bbox": [x1, y1, x2, y2],
                        "confidence": float(box.conf),
                        "class_id": cls_id,
                        "type": dtype,
                        "label": coco_name,
                    })
                    self.detections_by_type[dtype] = self.detections_by_type.get(dtype, 0) + 1
        return objects

    def annotate_multi(self, frame: np.ndarray, objects: list[dict],
                       cam_name: str, motion: bool) -> np.ndarray:
        """Draw colored bounding boxes by detection type."""
        annotated = frame.copy()

        # Scale annotations based on frame size
        h, w = annotated.shape[:2]
        scale = max(w / 640, 1.0)
        font_scale = 0.45 * scale
        thickness = max(int(2 * scale), 2)
        font_thick = max(int(1 * scale), 1)
        pad = int(6 * scale)

        for obj in objects:
            x1, y1, x2, y2 = obj["bbox"]
            color_key = obj["type"]
            color = tuple(self.class_colors.get(color_key, [0, 255, 136]))
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)
            label = f"{obj['label']} {obj['confidence']:.0%}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thick)
            cv2.rectangle(annotated, (x1, y1 - th - pad), (x1 + tw + pad, y1), color, -1)
            cv2.putText(annotated, label, (x1 + pad // 2, y1 - pad // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), font_thick)

        return annotated

    def process_frame_multi(self, frame: np.ndarray, cam_name: str) -> dict:
        """Process frame with multi-class detection."""
        self.total_frames += 1

        t0 = time.perf_counter()
        has_motion, _ = self.has_motion(frame)
        motion_ms = (time.perf_counter() - t0) * 1000

        result = {
            "has_motion": has_motion,
            "objects": [],
            "smart_ms": motion_ms,
        }

        if has_motion:
            self.motion_frames += 1
            t1 = time.perf_counter()
            objects = self.detect_objects(frame)
            detect_ms = (time.perf_counter() - t1) * 1000
            result["objects"] = objects
            result["smart_ms"] = motion_ms + detect_ms

            if objects:
                self.detection_frames += 1
                self.persons_detected += sum(1 for o in objects if o["type"] == "person")

        self.smart_inference_time += result["smart_ms"]
        return result

    def stats(self) -> dict:
        s = super().stats()
        s["detections_by_type"] = dict(self.detections_by_type)
        return s


def capture_loop(cam_cfg: dict, config: dict, device: str):
    """Background thread per camera."""
    global running

    cam_id = cam_cfg["id"]
    cam_name = cam_cfg["name"]
    password = os.getenv("CAM_PASSWORD", "")
    username = config["credentials"]["username"]
    ip = cam_cfg["ip"]
    rtsp_path = cam_cfg["rtsp_path"]
    url = f"rtsp://{username}:{password}@{ip}:554/{rtsp_path}"

    class_map = config["detection"]["class_map"]
    class_colors = config["detection"]["class_colors"]
    allowed = get_class_ids(cam_cfg["detect"], class_map)

    detector = MultiClassDetector(
        allowed_classes=allowed,
        class_colors=class_colors,
        class_map=class_map,
        model_name=config["detection"]["model"],
        device=device,
    )
    cam_detectors[cam_id] = detector

    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        print(f"[{cam_name}] Failed to connect to {ip}")
        return

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 15
    print(f"[{cam_name}] Connected: {w}x{h} @ {fps:.0f}fps — detecting: {cam_cfg['detect']}")

    saves = 0
    max_saves = 200

    last_process_time = 0
    min_interval = 0.15  # process at most ~7fps per camera

    try:
        while running and cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.1)
                continue

            # Skip frames to stay real-time — only process if enough time has passed
            now = time.perf_counter()
            if now - last_process_time < min_interval:
                # Still update the display frame even when skipping detection
                with frame_locks[cam_id]:
                    cam_frames[cam_id] = frame
                continue
            last_process_time = now

            result = detector.process_frame_multi(frame, cam_name)

            annotated = detector.annotate_multi(
                frame, result["objects"], cam_name, result["has_motion"])

            with frame_locks[cam_id]:
                cam_frames[cam_id] = annotated
                cam_stats[cam_id] = detector.stats()

            # Save captures on detection
            if result["objects"] and saves < max_saves:
                save_dir = CAPTURE_DIR / cam_id
                save_dir.mkdir(parents=True, exist_ok=True)
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                path = save_dir / f"{ts}_{detector.total_frames:06d}.jpg"
                cv2.imwrite(str(path), annotated)
                saves += 1

    except Exception as e:
        print(f"[{cam_name}] Error: {e}")
    finally:
        cap.release()


STREAM_WIDTH = 960  # downsample for web delivery


def generate_mjpeg(cam_id: str):
    while running:
        with frame_locks.get(cam_id, threading.Lock()):
            frame = cam_frames.get(cam_id)
        if frame is None:
            time.sleep(0.05)
            continue
        # Downsample for browser delivery
        h, w = frame.shape[:2]
        if w > STREAM_WIDTH:
            scale = STREAM_WIDTH / w
            frame = cv2.resize(frame, (STREAM_WIDTH, int(h * scale)))
        _, jpeg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n')
        time.sleep(0.2)  # ~5fps to browser — plenty for monitoring


# --- HTML ---
HTML_PAGE = """<!DOCTYPE html>
<html>
<head>
  <title>GhostCam</title>
  <style>
    * { margin: 0; padding: 0; box-sizing: border-box; }
    body { background: #0a0a0a; color: #e0e0e0; font-family: 'Courier New', monospace; }
    .header {
      padding: 10px 20px;
      background: #111;
      border-bottom: 1px solid #222;
      display: flex;
      justify-content: space-between;
      align-items: center;
    }
    .header h1 { font-size: 16px; color: #00ff88; letter-spacing: 2px; }
    .header .status { font-size: 12px; color: #666; }
    .grid {
      display: grid;
      grid-template-columns: 1fr 1fr;
      grid-template-rows: 1fr 1fr;
      height: calc(100vh - 85px);
      gap: 2px;
      padding: 2px;
    }
    .cam-cell {
      position: relative;
      background: #000;
      overflow: hidden;
    }
    .cam-cell img {
      width: 100%;
      height: 100%;
      object-fit: contain;
    }
    .cam-overlay {
      position: absolute;
      bottom: 0;
      left: 0;
      right: 0;
      padding: 6px 10px;
      background: rgba(0,0,0,0.7);
      font-size: 11px;
      display: flex;
      justify-content: space-between;
    }
    .cam-overlay .name { color: #00ff88; font-weight: bold; }
    .cam-overlay .stat { color: #888; }
    .cam-overlay .stat .val { color: #ccc; }
    .legend {
      padding: 6px 20px;
      background: #111;
      border-top: 1px solid #222;
      display: flex;
      gap: 20px;
      font-size: 11px;
    }
    .legend .item { display: flex; align-items: center; gap: 5px; }
    .legend .dot {
      width: 8px; height: 8px;
      border-radius: 50%;
      display: inline-block;
    }
  </style>
</head>
<body>
  <div class="header">
    <h1>GHOSTCAM</h1>
    <div class="status" id="global-status">connecting...</div>
  </div>
  <div class="grid">
    {% for cam in cameras %}
    <div class="cam-cell">
      <img src="/stream/{{ cam.id }}" alt="{{ cam.name }}" />
      <div class="cam-overlay">
        <span class="name">{{ cam.name }}</span>
        <span class="stat">
          skip: <span class="val" id="skip-{{ cam.id }}">—</span>
          | detections: <span class="val" id="det-{{ cam.id }}">—</span>
        </span>
      </div>
    </div>
    {% endfor %}
  </div>
  <div class="legend">
    <div class="item"><span class="dot" style="background:#00ff88"></span> Person</div>
    <div class="item"><span class="dot" style="background:#ffaa00"></span> Vehicle</div>
    <div class="item"><span class="dot" style="background:#00aaff"></span> Animal</div>
    <div class="item"><span class="dot" style="background:#ff55ff"></span> Package</div>
  </div>
  <script>
    const camIds = {{ cam_ids | tojson }};
    async function update() {
      try {
        const r = await fetch('/api/stats');
        const all = await r.json();
        let totalFrames = 0, totalMotion = 0;
        for (const id of camIds) {
          const s = all[id];
          if (!s) continue;
          totalFrames += s.total_frames;
          totalMotion += s.motion_frames;
          document.getElementById('skip-' + id).textContent = s.skip_percentage + '%';
          const types = s.detections_by_type || {};
          const parts = Object.entries(types).map(([k,v]) => k + ':' + v);
          document.getElementById('det-' + id).textContent = parts.join(' ') || '—';
        }
        const globalSkip = totalFrames > 0
          ? (((totalFrames - totalMotion) / totalFrames) * 100).toFixed(0) : 0;
        document.getElementById('global-status').textContent =
          totalFrames + ' frames | ' + globalSkip + '% skipped | ' + camIds.length + ' cams';
      } catch(e) {}
    }
    setInterval(update, 1000);
    update();
  </script>
</body>
</html>"""


@app.route('/')
def index():
    config = load_config()
    cameras = config["cameras"]
    cam_ids = [c["id"] for c in cameras]
    return render_template_string(HTML_PAGE, cameras=cameras, cam_ids=cam_ids)


@app.route('/stream/<cam_id>')
def stream(cam_id):
    return Response(generate_mjpeg(cam_id),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/api/stats')
def api_stats():
    return jsonify(dict(cam_stats))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GhostCam Multi-Camera Server")
    parser.add_argument("--port", type=int, default=8085)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    # Force TCP for all RTSP — prevents UDP packet loss artifacts
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

    config = load_config()
    device = args.device or auto_device()

    # Init shared state and start capture threads
    for cam_cfg in config["cameras"]:
        cid = cam_cfg["id"]
        cam_frames[cid] = None
        cam_stats[cid] = {}
        frame_locks[cid] = threading.Lock()
        t = threading.Thread(target=capture_loop, args=(cam_cfg, config, device), daemon=True)
        t.start()
        time.sleep(0.5)  # stagger model loads

    print(f"\nGhostCam live: http://crucible:{args.port}")
    app.run(host="0.0.0.0", port=args.port, threaded=True)
