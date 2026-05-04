import cv2


class Visualiser:
    def __init__(self):
        self.total_detections = 0
        self.unique_plates = set()

    def update_stats(self, plate_text):
        if plate_text:
            self.total_detections += 1
            self.unique_plates.add(plate_text)

    def get_box_color(self, det_conf, ocr_ok):
        if not ocr_ok:
            return (0, 0, 255)
        if det_conf >= 0.70:
            return (0, 255, 0)
        return (0, 255, 255)

    def draw(self, frame, box, plate_text, det_conf, ocr_conf, fps, model_name, db_ok):
        x1, y1, x2, y2 = box
        color = self.get_box_color(det_conf, bool(plate_text))

        label = "{} ({:.2f})".format(plate_text, ocr_conf) if plate_text else "OCR FAIL {:.2f}".format(det_conf)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, label, (x1, max(25, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        cv2.putText(frame, "FPS: {:.1f}".format(fps), (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.putText(frame, "Model: {}".format(model_name.upper()), (frame.shape[1] - 250, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.putText(frame, "Total: {}".format(self.total_detections), (20, frame.shape[0] - 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.putText(frame, "Unique: {}".format(len(self.unique_plates)), (20, frame.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.putText(frame, "DB: OK" if db_ok else "DB: ERR",
                    (frame.shape[1] - 160, frame.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 255, 0) if db_ok else (0, 0, 255), 2)

        return frame