# ocr_utils.py
import cv2
import numpy as np
import pytesseract
import re

# ---------- (Windows only) set Tesseract path ----------
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

def clean_ocr_text(text: str) -> str:
    """
    Clean OCR output to remove noise and gibberish lines.
    """
    # Keep only allowed characters (incl. newlines)
    text = re.sub(r"[^A-Za-z0-9 ,.:;@/\-\n]", "", text)

    lines = []
    for ln in text.splitlines():
        ln = ln.strip()
        if len(ln) < 3:
            continue
        # Filter out gibberish: long random alphabet-only strings
        if re.match(r"^[A-Za-z]{10,}$", ln):
            continue
        lines.append(ln)

    return "\n".join(lines)


def ocr_try_variants(bgr_crop: np.ndarray) -> str:
    """
    Try multiple preprocessing variants and PSM configs to improve OCR.
    """
    if bgr_crop is None or bgr_crop.size == 0:
        return ""

    # Convert to grayscale
    gray = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2GRAY)

    # Resize small images
    h, w = gray.shape[:2]
    if h < 600:
        scale = 600 / h
        gray = cv2.resize(gray, (int(w * scale), 600), interpolation=cv2.INTER_CUBIC)

    # Preprocessing variants
    variants = [
        gray,
        cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1],
        cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 31, 15
        ),
        cv2.medianBlur(gray, 3),
        255 - gray
    ]

    # Recommended PSM modes for block/line text
    psms = [6, 7, 11]

    best_text, best_score = "", 0
    for imgv in variants:
        for psm in psms:
            config = f"--oem 3 --psm {psm}"
            txt = pytesseract.image_to_string(imgv, lang="eng", config=config).strip()

            # Score: count alphanumeric characters
            score = len(re.findall(r"[A-Za-z0-9]", txt))
            if score > best_score:
                best_text, best_score = txt, score

    return best_text


def run_ocr_on_crop(bgr_crop: np.ndarray) -> str:
    """
    Full OCR pipeline: preprocessing + OCR + cleaning.
    """
    raw_text = ocr_try_variants(bgr_crop)
    return clean_ocr_text(raw_text)
