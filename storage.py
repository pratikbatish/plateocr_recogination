import csv
import sqlite3
from datetime import datetime
from pathlib import Path

import cv2


class DetectionStorage:
    def __init__(self):
        self.logs_dir = Path("logs")
        self.detections_dir = Path("detections")
        self.db_path = self.logs_dir / "detections.db"
        self.csv_path = self.logs_dir / "detections.csv"
        self.last_seen = {}
        self.last_write_ok = True

        self.logs_dir.mkdir(exist_ok=True)
        self.detections_dir.mkdir(exist_ok=True)

        self.conn = sqlite3.connect(str(self.db_path))
        self.create_table()
        self.create_csv()

    def create_table(self):
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS detections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                plate_text TEXT,
                confidence REAL,
                timestamp TEXT,
                image_path TEXT,
                model_used TEXT,
                fps REAL
            )
        """)
        self.conn.commit()

    def create_csv(self):
        if not self.csv_path.exists():
            with self.csv_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "id", "plate_text", "confidence",
                    "timestamp", "image_path", "model_used", "fps"
                ])

    def is_duplicate(self, plate_text):
        now = datetime.now()

        if plate_text not in self.last_seen:
            self.last_seen[plate_text] = now
            return False

        diff = (now - self.last_seen[plate_text]).total_seconds()

        if diff < 5:
            return True

        self.last_seen[plate_text] = now
        return False

    def save_crop(self, plate_img, plate_text):
        today = datetime.now().strftime("%Y-%m-%d")
        folder = self.detections_dir / today
        folder.mkdir(parents=True, exist_ok=True)

        filename = "{}_{}.jpg".format(
            plate_text,
            datetime.now().strftime("%H%M%S")
        )

        path = folder / filename
        cv2.imwrite(str(path), plate_img)
        return path

    def save_detection(self, plate_text, confidence, plate_img, model_used="yolov5", fps=0.0):
        if not plate_text:
            return False, "empty"

        if self.is_duplicate(plate_text):
            return False, "duplicate"

        try:
            timestamp = datetime.now().isoformat()
            image_path = self.save_crop(plate_img, plate_text)

            cursor = self.conn.cursor()
            cursor.execute("""
                INSERT INTO detections
                (plate_text, confidence, timestamp, image_path, model_used, fps)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                plate_text,
                confidence,
                timestamp,
                str(image_path),
                model_used,
                fps
            ))

            self.conn.commit()
            row_id = cursor.lastrowid

            with self.csv_path.open("a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    row_id,
                    plate_text,
                    confidence,
                    timestamp,
                    str(image_path),
                    model_used,
                    fps
                ])

            self.last_write_ok = True
            return True, "saved"

        except Exception as e:
            self.last_write_ok = False
            return False, str(e)

    def close(self):
        self.conn.close()