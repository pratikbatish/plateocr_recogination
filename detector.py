import pathlib
import platform
from typing import List, Dict, Any

import torch
import numpy as np

from config import Config


if platform.system() == "Windows":
    pathlib.PosixPath = pathlib.WindowsPath


class NumberPlateDetector:
    def __init__(self, model_name: str = Config.DEFAULT_MODEL) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = None
        self.model_name = model_name
        self.load_model(model_name)

    def unload_model(self) -> None:
        self.model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def load_model(self, model_name: str) -> None:
        self.unload_model()
        self.model_name = model_name

        if model_name == "yolov5":
            self._load_yolov5()
        elif model_name == "yolov8":
            self._load_yolov8()
        else:
            raise ValueError("Unsupported model: {}".format(model_name))

    def _load_yolov5(self) -> None:
        if not Config.YOLOV5_WEIGHTS.exists():
            raise FileNotFoundError("Missing weights: {}".format(Config.YOLOV5_WEIGHTS))

        self.model = torch.hub.load(
            str(Config.YOLOV5_DIR),
            "custom",
            path=str(Config.YOLOV5_WEIGHTS),
            source="local"
        )

        self.model.conf = Config.CONFIDENCE_THRESHOLD
        self.model.iou = Config.IOU_THRESHOLD
        self.model.to(self.device)
        self.model.eval()

    def _load_yolov8(self) -> None:
        if not Config.YOLOV8_WEIGHTS.exists():
            raise FileNotFoundError("Missing weights: {}".format(Config.YOLOV8_WEIGHTS))

        from ultralytics import YOLO
        self.model = YOLO(str(Config.YOLOV8_WEIGHTS))

    def switch_model(self) -> None:
        if self.model_name == "yolov5":
            self.load_model("yolov8")
        else:
            self.load_model("yolov5")

    def detect(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        if self.model_name == "yolov5":
            return self._detect_yolov5(frame)
        return self._detect_yolov8(frame)

    def _detect_yolov5(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        results = self.model(frame, size=Config.IMAGE_SIZE)
        detections = []

        for *box, confidence, class_id in results.xyxy[0].cpu().numpy():
            x1, y1, x2, y2 = [int(v) for v in box]

            detections.append({
                "box": (x1, y1, x2, y2),
                "confidence": float(confidence),
                "class_id": int(class_id),
                "model": "yolov5"
            })

        return detections

    def _detect_yolov8(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        results = self.model.predict(
            frame,
            conf=Config.CONFIDENCE_THRESHOLD,
            iou=Config.IOU_THRESHOLD,
            imgsz=Config.IMAGE_SIZE,
            device=self.device,
            verbose=False
        )

        detections = []

        for result in results:
            for box in result.boxes:
                xyxy = box.xyxy[0].cpu().numpy()
                confidence = float(box.conf[0].cpu().numpy())
                class_id = int(box.cls[0].cpu().numpy())

                x1, y1, x2, y2 = [int(v) for v in xyxy]

                detections.append({
                    "box": (x1, y1, x2, y2),
                    "confidence": confidence,
                    "class_id": class_id,
                    "model": "yolov8"
                })

        return detections