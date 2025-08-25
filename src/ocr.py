import os
import time
import requests
from PIL import Image
from typing import Dict, List
import cv2
import numpy as np

def preprocess_image(input_path: str, output_path: str) -> None:
    """
    Preprocess image with OpenCV: grayscale, denoise, threshold, deskew.
    Saves processed image to output_path.
    """
    img = cv2.imread(input_path, cv2.IMREAD_GRAYSCALE)

    # Denoise
    img = cv2.fastNlMeansDenoising(img, None, 30, 7, 21)

    # Threshold (binarize)
    _, img = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Deskew (find angle)
    coords = np.column_stack(np.where(img > 0))
    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle
    (h, w) = img.shape[:2]
    M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    cv2.imwrite(output_path, img)

OCR_URL = "https://api.ocr.space/parse/image"

def _compress_image(input_path: str, output_path: str, quality: int = 90) -> None:
    img = Image.open(input_path).convert("RGB")
    img.save(output_path, "JPEG", optimize=True, quality=quality)

def _ocr_space_image(image_path: str, api_key: str, lang: str = "eng", timeout: int = 60) -> str:
    with open(image_path, "rb") as f:
        payload = {
            "apikey": api_key,
            "language": lang,
            "scale": True,
            "OCREngine": 2,     # your original choice
        }
        resp = requests.post(OCR_URL, files={"file": f}, data=payload, timeout=timeout)

    # Safe parse
    try:
        result = resp.json()
    except Exception:
        print("❌ Could not parse API response!")
        print("Raw response:", resp.text[:500])
        return ""

    if isinstance(result, dict) and result.get("IsErroredOnProcessing"):
        print("❌ API Error:", result.get("ErrorMessage"))
        return ""

    text = ""
    if isinstance(result, dict) and "ParsedResults" in result:
        for parsed in result["ParsedResults"]:
            text += parsed.get("ParsedText", "")

    return text.strip()

def images_to_txt(
    images_dir: str,
    txt_out_dir: str,
    quality: int = 90,
    lang: str = "eng",
    sleep_between_calls: float = 0.8
) -> List[str]:
    """
    Convert all images in images_dir to .txt files in txt_out_dir using OCR.Space.
    Returns list of created txt file paths.
    """
    api_key = os.getenv("OCRSPACE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OCRSPACE_API_KEY not set. Use:\n"
            '  PowerShell (session): $env:OCRSPACE_API_KEY="YOUR_KEY"\n'
            '  PowerShell (persist): setx OCRSPACE_API_KEY "YOUR_KEY"\n'
        )

    os.makedirs(txt_out_dir, exist_ok=True)

    created = []
    for name in os.listdir(images_dir):
        if not name.lower().endswith((".png", ".jpg", ".jpeg")):
            continue

        in_path = os.path.join(images_dir, name)
        compressed_path = os.path.join(images_dir, f"__compressed_{os.path.splitext(name)[0]}.jpg")

        _compress_image(in_path, compressed_path, quality=quality)
        print(f"Processing {name}...")

        extracted = _ocr_space_image(compressed_path, api_key, lang=lang)
        out_name = f"{os.path.splitext(name)[0]}.txt"
        out_path = os.path.join(txt_out_dir, out_name)

        with open(out_path, "w", encoding="utf-8") as f:
            f.write(extracted)

        print(f"✅ Saved: {out_path}\n")
        created.append(out_path)

        # Gentle throttle to be nice to the API / avoid rate limits
        time.sleep(sleep_between_calls)

        # Clean temp file
        try:
            os.remove(compressed_path)
        except Exception:
            pass

    if not created:
        print("ℹ️ No images found in", images_dir)
    return created
