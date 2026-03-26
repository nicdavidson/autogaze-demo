#!/usr/bin/env python3
"""Quick server to show snapshots from all cameras for identification."""

import threading
import cv2
import numpy as np
from flask import Flask, Response, render_template_string

app = Flask(__name__)

CAMS = {
    "236": "192.168.76.236",
    "240": "192.168.76.240",
    "243": "192.168.76.243",
    "244": "192.168.76.244",
}
CREDS = "admin:Fluxxy1717"

frames = {}
frame_lock = threading.Lock()
running = True

HTML = """<!DOCTYPE html>
<html>
<head>
  <title>GhostCam — Identify Cameras</title>
  <style>
    * { margin: 0; padding: 0; box-sizing: border-box; }
    body { background: #0a0a0a; color: #e0e0e0; font-family: 'Courier New', monospace; padding: 20px; }
    h1 { color: #00ff88; margin-bottom: 20px; font-size: 20px; }
    .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
    .cam {
      background: #111;
      border: 1px solid #222;
      border-radius: 4px;
      overflow: hidden;
    }
    .cam .label {
      padding: 8px 12px;
      background: #1a1a1a;
      font-size: 16px;
      color: #00ff88;
      border-bottom: 1px solid #222;
    }
    .cam img { width: 100%; display: block; }
  </style>
</head>
<body>
  <h1>GHOSTCAM // CAMERA IDENTIFICATION</h1>
  <p style="color:#666; margin-bottom:16px;">Live feeds — which camera is which?</p>
  <div class="grid">
    {% for id, ip in cams.items() %}
    <div class="cam">
      <div class="label">{{ ip }} (cam_{{ id }})</div>
      <img src="/feed/{{ id }}" />
    </div>
    {% endfor %}
  </div>
</body>
</html>"""


def capture_loop(cam_id, ip):
    global frames, running
    url = f"rtsp://{CREDS}@{ip}:554/h264Preview_01_sub"
    cap = cv2.VideoCapture(url)
    while running and cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            continue
        with frame_lock:
            frames[cam_id] = frame
    cap.release()


def generate(cam_id):
    while running:
        with frame_lock:
            frame = frames.get(cam_id)
        if frame is None:
            import time; time.sleep(0.05)
            continue
        _, jpeg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n')
        import time; time.sleep(0.066)  # ~15fps


@app.route('/')
def index():
    return render_template_string(HTML, cams=CAMS)


@app.route('/feed/<cam_id>')
def feed(cam_id):
    if cam_id not in CAMS:
        return "Not found", 404
    return Response(generate(cam_id),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


if __name__ == "__main__":
    for cid, cip in CAMS.items():
        t = threading.Thread(target=capture_loop, args=(cid, cip), daemon=True)
        t.start()

    print("Camera ID page: http://crucible:8085")
    app.run(host="0.0.0.0", port=8085, threaded=True)
