import time

import cv2

from config import Config
from detector import NumberPlateDetector
from ocr_engine import OCREngine
from storage import DetectionStorage
from visualiser import Visualiser


def crop_plate(frame, box, padding=60):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box

    x1 = max(0, x1 - padding)
    y1 = max(0, y1 - padding)
    x2 = min(w, x2 + padding)
    y2 = min(h, y2 + padding)

    if x2 <= x1 or y2 <= y1:
        return None

    return frame[y1:y2, x1:x2]


def main():
    detector = NumberPlateDetector(Config.DEFAULT_MODEL)
    ocr = OCREngine()
    storage = DetectionStorage()
    visualiser = Visualiser()

    cap = cv2.VideoCapture(Config.CAMERA_SOURCE)

    if not cap.isOpened():
        print("Camera not opening")
        return

    print("System started.")
    print("Press Q to quit.")
    print("Press M to switch YOLOv5 / YOLOv8.")

    prev_time = time.perf_counter()
    fps = 0.0

    while True:
        ret, frame = cap.read()

        if not ret:
            print("Frame not received")
            break

        current_time = time.perf_counter()
        elapsed = current_time - prev_time
        prev_time = current_time

        if elapsed > 0:
            fps = 1.0 / elapsed

        detections = detector.detect(frame)

        for det in detections:
            det_conf = det["confidence"]
            plate_crop = crop_plate(frame, det["box"], padding=60)

            plate_text = ""
            ocr_conf = 0.0

            if plate_crop is not None:
                plate_text, ocr_conf = ocr.read_plate(plate_crop)

            if plate_text:
                saved, msg = storage.save_detection(
                    plate_text=plate_text,
                    confidence=ocr_conf,
                    plate_img=plate_crop,
                    model_used=detector.model_name,
                    fps=fps
                )

                if saved:
                    print("Saved:", plate_text)
                    visualiser.update_stats(plate_text)
                elif msg == "duplicate":
                    print("Duplicate skipped:", plate_text)

            frame = visualiser.draw(
                frame=frame,
                box=det["box"],
                plate_text=plate_text,
                det_conf=det_conf,
                ocr_conf=ocr_conf,
                fps=fps,
                model_name=detector.model_name,
                db_ok=storage.last_write_ok
            )

        cv2.imshow(Config.WINDOW_NAME, frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        if key == ord("m"):
            try:
                print("Switching model...")
                detector.switch_model()
                print("Now using:", detector.model_name)
            except Exception as e:
                print("Model switch failed:", e)

    cap.release()
    storage.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()