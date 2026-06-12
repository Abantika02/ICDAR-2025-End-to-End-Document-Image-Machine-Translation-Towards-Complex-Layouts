import os
import base64
import json
import time
from tqdm import tqdm
import dotenv
from mistralai import Mistral, ImageURLChunk

# Load your API key from .env
dotenv.load_dotenv()

def image_file_to_data_uri(path: str) -> str:
    """
    Read an image file and return a data URI string.
    """
    ext = os.path.splitext(path)[1].lower()
    if ext in ['.jpg', '.jpeg']:
        mime = 'jpeg'
    elif ext == '.png':
        mime = 'png'
    else:
        mime = 'octet-stream'
    with open(path, 'rb') as f:
        raw = f.read()
    b64 = base64.b64encode(raw).decode('utf-8')
    return f"data:image/{mime};base64,{b64}"

def perform_ocr(image_path: str) -> str:
    """
    Perform OCR on a single image using Mistral's dedicated OCR model.
    Returns the full extracted text by concatenating each page.markdown.
    """
    client = Mistral(api_key=os.environ["MISTRAL_API_KEY"])
    data_uri = image_file_to_data_uri(image_path)
    chunk   = ImageURLChunk(image_url=data_uri)

    # Call the OCR endpoint
    resp = client.ocr.process(
        model="mistral-ocr-latest",
        document=chunk,
        include_image_base64=False
    )

    # resp.pages is a list of OCRPageObject; each has a .markdown field
    full_text = "\n\n".join(page.markdown for page in resp.pages)  # :contentReference[oaicite:0]{index=0}
    return full_text

def main():
    test_images_dir = r"D:\\TestData\\testset" #r"D:\\Data\\output_valid_img"
    testset_json_path =  r"D:\\TestData\\testset_wo_label.json" #r"D:\\Data\\valid_dataset.json"

    output_json_path  = "extracted_texts_mistral_ocr_testdataset.json"

    # Load list of test-image metadata
    with open(testset_json_path, "r", encoding="utf-8") as f:
        test_data = [json.loads(line) for line in f if line.strip()]

    extracted_texts = {}

    for item in tqdm(test_data, desc="OCR’ing images"):
        img_name = item.get("img_name")
        if not img_name:
            continue

        img_path = os.path.join(test_images_dir, img_name)
        if not os.path.exists(img_path):
            print(f"⚠️  Image not found: {img_path}")
            continue

        # Retry up to 3 times
        text = ""
        for attempt in range(3):
            try:
                text = perform_ocr(img_path)
                if text:
                    break
            except Exception as e:
                print(f"  Attempt {attempt+1} failed for {img_name}: {e}")
                time.sleep(2 ** attempt)

        if text:
            extracted_texts[img_name] = text
            print(f"✅  {img_name}")
        else:
            print(f"❌  {img_name} (all retries failed)")

        time.sleep(0.5)  # brief pause to avoid rate limits

    # Save all results
    with open(output_json_path, "w", encoding="utf-8") as out:
        json.dump(extracted_texts, out, indent=2, ensure_ascii=False)

    print(f"All OCR results saved to {output_json_path}")

if __name__ == "__main__":
    main()
