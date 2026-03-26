"""
GhostCam Event Store — SQLite-backed detection event log.

Stores detection events with cropped images for review and labeling.
"""

import json
import sqlite3
import threading
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

DB_PATH = Path(__file__).parent.parent / "data" / "events.db"
CROPS_DIR = Path(__file__).parent.parent / "data" / "crops"


class EventStore:
    """Thread-safe SQLite event store."""

    def __init__(self, db_path: Path = DB_PATH, crops_dir: Path = CROPS_DIR):
        self.db_path = db_path
        self.crops_dir = crops_dir
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.crops_dir.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._init_db()

    def _get_conn(self) -> sqlite3.Connection:
        if not hasattr(self._local, "conn"):
            self._local.conn = sqlite3.connect(str(self.db_path))
            self._local.conn.row_factory = sqlite3.Row
        return self._local.conn

    def _init_db(self):
        conn = sqlite3.connect(str(self.db_path))
        conn.execute("""
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                camera TEXT NOT NULL,
                detection_type TEXT NOT NULL,
                label TEXT NOT NULL,
                confidence REAL NOT NULL,
                bbox TEXT NOT NULL,
                crop_path TEXT,
                user_label TEXT,
                notes TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_events_timestamp ON events(timestamp DESC)
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_events_camera ON events(camera)
        """)
        conn.commit()
        conn.close()

    def add_event(self, camera: str, frame: np.ndarray,
                  detection: dict, timestamp: str | None = None) -> int:
        """Save a detection event with cropped image. Returns event ID."""
        ts = timestamp or datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        bbox = detection["bbox"]
        x1, y1, x2, y2 = bbox

        # Crop with padding
        h, w = frame.shape[:2]
        pad_x = int((x2 - x1) * 0.15)
        pad_y = int((y2 - y1) * 0.15)
        cx1 = max(0, x1 - pad_x)
        cy1 = max(0, y1 - pad_y)
        cx2 = min(w, x2 + pad_x)
        cy2 = min(h, y2 + pad_y)
        crop = frame[cy1:cy2, cx1:cx2]

        # Save crop
        crop_filename = f"{camera}_{ts}_{detection['label']}.jpg"
        crop_path = self.crops_dir / crop_filename
        cv2.imwrite(str(crop_path), crop, [cv2.IMWRITE_JPEG_QUALITY, 85])

        # Insert event
        conn = self._get_conn()
        cursor = conn.execute("""
            INSERT INTO events (timestamp, camera, detection_type, label,
                              confidence, bbox, crop_path)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            ts, camera, detection["type"], detection["label"],
            detection["confidence"], json.dumps(bbox), crop_filename
        ))
        conn.commit()
        return cursor.lastrowid

    def get_events(self, limit: int = 50, offset: int = 0,
                   camera: str | None = None,
                   detection_type: str | None = None) -> list[dict]:
        """Get recent events, newest first."""
        conn = self._get_conn()
        query = "SELECT * FROM events WHERE 1=1"
        params = []

        if camera:
            query += " AND camera = ?"
            params.append(camera)
        if detection_type:
            query += " AND detection_type = ?"
            params.append(detection_type)

        query += " ORDER BY id DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])

        rows = conn.execute(query, params).fetchall()
        return [dict(row) for row in rows]

    def update_label(self, event_id: int, user_label: str,
                     notes: str | None = None) -> bool:
        """User labels/tags an event."""
        conn = self._get_conn()
        conn.execute("""
            UPDATE events SET user_label = ?, notes = ? WHERE id = ?
        """, (user_label, notes, event_id))
        conn.commit()
        return True

    def get_event(self, event_id: int) -> dict | None:
        conn = self._get_conn()
        row = conn.execute("SELECT * FROM events WHERE id = ?", (event_id,)).fetchone()
        return dict(row) if row else None

    def get_stats(self) -> dict:
        conn = self._get_conn()
        total = conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
        labeled = conn.execute("SELECT COUNT(*) FROM events WHERE user_label IS NOT NULL").fetchone()[0]
        by_type = {}
        for row in conn.execute("SELECT detection_type, COUNT(*) as cnt FROM events GROUP BY detection_type"):
            by_type[row[0]] = row[1]
        by_camera = {}
        for row in conn.execute("SELECT camera, COUNT(*) as cnt FROM events GROUP BY camera"):
            by_camera[row[0]] = row[1]
        return {
            "total_events": total,
            "labeled": labeled,
            "unlabeled": total - labeled,
            "by_type": by_type,
            "by_camera": by_camera,
        }
