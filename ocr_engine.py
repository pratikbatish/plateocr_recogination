import re
from typing import Tuple

import cv2
import pytesseract


class OCREngine:
    def __init__(self) -> None:
        # Set your Tesseract path (adjust if different)
        pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

    def clean_text(self, text: str) -> str:
        """
        Clean OCR text and try to extract valid number plate
        """
        text = text.upper()
        text = re.sub(r"[^A-Z0-9]", "", text)

        # Fix common OCR mistakes
        text = text.replace("O", "0")
        text = text.replace("I", "1")
        text = text.replace("Z", "2")
        text = text.replace("S", "5")

        # Try to match Indian number plate pattern
        match = re.search(r"[A-Z]{2}[0-9]{2}[A-Z]{1,2}[0-9]{4}", text)

        if match:
            return match.group(0)

        # fallback: return trimmed string
        if len(text) > 10:
            text = text[:10]

        return text

    def read_plate(self, plate_img) -> Tuple[str, float]:
        try:
            if plate_img is None:
                return "", 0.0

            # Convert to grayscale
            gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)

            # Resize (VERY IMPORTANT)
            gray = cv2.resize(gray, None, fx=5, fy=5, interpolation=cv2.INTER_CUBIC)

            # Threshold (improves contrast)
            _, thresh = cv2.threshold(
                gray,
                0,
                255,
                cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )

            # OCR
            raw_text = pytesseract.image_to_string(
                thresh,
                config="--psm 6 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
            )

            cleaned = self.clean_text(raw_text)

            print("OCR RAW:", raw_text)
            print("OCR CLEAN:", cleaned)

            if len(cleaned) < 4:
                return "", 0.0

            return cleaned, 0.9

        except Exception as e:
            print("OCR error:", e)
            return "", 0.0