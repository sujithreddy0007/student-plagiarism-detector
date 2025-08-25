import requests
from PIL import Image
import os
import time

API_KEY = "K88350950988957"  # Replace with your OCR.Space API key
OCR_URL = "https://api.ocr.space/parse/image"


def compress_and_resize_image(input_path, output_path, quality=70, max_size=(1600, 1600)):
    """
    Compress + resize image for faster OCR upload.
    - quality: JPEG compression quality
    - max_size: maximum (width, height)
    """
    img = Image.open(input_path)
    img = img.convert("RGB")

    # Resize if too large
    img.thumbnail(max_size, Image.Resampling.LANCZOS)

    # Save compressed
    img.save(output_path, "JPEG", optimize=True, quality=quality)


def ocr_space_image(image_path, lang='eng', retries=3, timeout=120):
    """
    Send image to OCR.Space API and return extracted text.
    Retries on timeout or connection error.
    """
    for attempt in range(retries):
        try:
            with open(image_path, 'rb') as f:
                payload = {
                    'apikey': API_KEY,
                    'language': lang,
                    'scale': True,
                    'OCREngine': 2
                }
                response = requests.post(OCR_URL, files={'file': f}, data=payload, timeout=timeout)
                result = response.json()
        except requests.exceptions.ReadTimeout:
            print(f"⚠️ Timeout on attempt {attempt+1}/{retries}, retrying...")
            time.sleep(5)
            continue
        except Exception as e:
            print("❌ API Request failed:", str(e))
            return ""

        if isinstance(result, dict) and result.get("IsErroredOnProcessing"):
            print("❌ API Error:", result.get("ErrorMessage"))
            return ""

        text = ""
        if isinstance(result, dict) and "ParsedResults" in result:
            for parsed in result["ParsedResults"]:
                text += parsed.get("ParsedText", "")

        return text.strip()

    print("❌ Failed after multiple retries")
    return ""


def process_images(folder_path):
    """Process all images in a folder and save extracted text (same folder)."""
    for filename in os.listdir(folder_path):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            input_path = os.path.join(folder_path, filename)
            compressed_path = os.path.join(folder_path, "compressed_" + filename.split('.')[0] + ".jpg")
            
            compress_and_resize_image(input_path, compressed_path)
            
            print(f"📄 Processing {filename}...")
            extracted_text = ocr_space_image(compressed_path)
            
            output_txt = os.path.join(folder_path, filename.split('.')[0] + ".txt")
            with open(output_txt, "w", encoding="utf-8") as f:
                f.write(extracted_text)
            
            print(f"✅ Done! Extracted text saved to {output_txt}\n")


def images_to_txt(images_dir, txt_dir):
    """
    Convert all images in images_dir into .txt files inside txt_dir.
    """
    os.makedirs(txt_dir, exist_ok=True)

    for file in os.listdir(images_dir):
        if file.lower().endswith((".png", ".jpg", ".jpeg")):
            img_path = os.path.join(images_dir, file)
            txt_filename = os.path.splitext(file)[0] + ".txt"
            txt_path = os.path.join(txt_dir, txt_filename)

            print(f"📝 OCR processing: {file} -> {txt_filename}")
            try:
                # ✅ Fixed: use ocr_space_image instead of ocr_image
                text = ocr_space_image(img_path)
                with open(txt_path, "w", encoding="utf-8") as f:
                    f.write(text.strip())
            except Exception as e:
                print(f"⚠️ OCR failed for {file}: {e}")


if __name__ == "__main__":
    folder = r"C:\Users\user1\Desktop\Tessaract_test\images"  # Change this to your images folder
    process_images(folder)
