from pathlib import Path


class Config:
    """
    Central configuration for ANPR system
    """

    # =============================
    # ROOT PATHS
    # =============================
    ROOT_DIR = Path(__file__).resolve().parent

    YOLOV5_DIR = ROOT_DIR / "yolov5"
    WEIGHTS_DIR = ROOT_DIR / "weights"

    # =============================
    # MODEL WEIGHTS
    # =============================
    YOLOV5_WEIGHTS = WEIGHTS_DIR / "yolov5s_best.pt"
    YOLOV8_WEIGHTS = WEIGHTS_DIR / "yolov8n_best.pt"

    DEFAULT_MODEL = "yolov5"  # or "yolov8"

    # =============================
    # CAMERA SETTINGS
    # =============================
    CAMERA_SOURCE = 0
    FRAME_WIDTH = 1280
    FRAME_HEIGHT = 720

    # =============================
    # DETECTION SETTINGS
    # =============================
    IMAGE_SIZE = 640
    CONFIDENCE_THRESHOLD = 0.5
    IOU_THRESHOLD = 0.45

    # =============================
    # OCR SETTINGS
    # =============================
    OCR_MIN_LENGTH = 4

    # =============================
    # DISPLAY SETTINGS
    # =============================
    WINDOW_NAME = "ANPR System"

    # =============================
    # STORAGE SETTINGS
    # =============================
    DUPLICATE_TIME_WINDOW = 5  # seconds

    LOGS_DIR = ROOT_DIR / "logs"
    DETECTIONS_DIR = ROOT_DIR / "detections"

    # =============================
    # BENCHMARK SETTINGS (future)
    # =============================
    TEST_IMAGES_DIR = ROOT_DIR / "test_images"