#!/usr/bin/env python3
import os
import json
import torch
from PIL import Image
from tqdm import tqdm
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

# ───────────────────────────────────────────────────────────────────────────────
#     ADJUST THESE PATHS TO YOUR ENVIRONMENT BEFORE RUNNING
# ───────────────────────────────────────────────────────────────────────────────

# (1) Where your fine‐tuned TrOCR model is stored:
#     This directory contains config.json, model.safetensors, etc.
TROCR_MODEL_DIR = "/home/woody/iwi5/iwi5294h/fune_tuned_trocr"

# (2) The original base TrOCR checkpoint ID that you started from:
#     e.g. "microsoft/trocr-base-handwritten" (or whatever you used)
BASE_TROCR_CHECKPOINT = "microsoft/trocr-base-handwritten"

# (3) Path to your “main” validation JSON (array or JSONL). Each entry has at least "img_name".
VALID_JSON     = "/home/vault/iwi5/iwi5294h/data_ocr/Dataset/jsons/validset.json"
VALID_IMG_DIR  = "/home/vault/iwi5/iwi5294h/data_ocr/Dataset/imgs/validset"
OUT_VALID_RENDERED = "/home/hpc/iwi5/iwi5294h/Abantika/reorder/TrOCR/Output/rendered_validset_trOCR.json"

# (4) (Optional) Test set JSON + images:
TEST_JSON        = "/home/vault/iwi5/iwi5294h/data_ocr/Dataset/jsons/testset_wo_label.json"
TEST_IMG_DIR     = "/home/vault/iwi5/iwi5294h/data_ocr/Dataset/imgs/testset"
OUT_TEST_RENDERED = "/home/hpc/iwi5/iwi5294h/Abantika/reorder/TrOCR/Output/rendered_testset_trOCR.json"

# ───────────────────────────────────────────────────────────────────────────────
#    DEVICE SELECTION
# ───────────────────────────────────────────────────────────────────────────────
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[INFO] Using device: {DEVICE}")

# ───────────────────────────────────────────────────────────────────────────────
#    UTILITY: load JSON (array or JSONL), and save a flat dict to JSON
# ───────────────────────────────────────────────────────────────────────────────

def load_json_or_jsonl(path: str):
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, list):
                return data
            return [data]
    except (json.JSONDecodeError, ValueError):
        out = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return out

def save_flat_dict(path: str, d: dict):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fout:
        json.dump(d, fout, ensure_ascii=False, indent=2)

# ───────────────────────────────────────────────────────────────────────────────
#    MAIN INFERENCE: batch through TrOCR
# ───────────────────────────────────────────────────────────────────────────────

def run_trocr_inference(json_path: str, img_dir: str, processor, model, device: str, batch_size: int = 8):
    entries = load_json_or_jsonl(json_path)
    print(f"[INFO] Loaded {len(entries)} records from {json_path}")

    flat_outputs = {}
    total = len(entries)
    for i in range(0, total, batch_size):
        batch = entries[i : i + batch_size]
        pil_images = []
        img_names  = []

        for entry in batch:
            img_name = entry.get("img_name")
            if not isinstance(img_name, str):
                raise ValueError(f"Each entry must have a string 'img_name'; got: {entry!r}")
            img_path = os.path.join(img_dir, img_name)
            if not os.path.exists(img_path):
                raise FileNotFoundError(f"Image not found on disk: {img_path}")

            pil = Image.open(img_path).convert("RGB")
            pil_images.append(pil)
            img_names.append(img_name)

        print(f"[DEBUG] Processing batch {i//batch_size + 1} / {((total + batch_size - 1)//batch_size)}")
        encoding = processor(images=pil_images, return_tensors="pt", padding=True).to(device)

        with torch.no_grad():
            gen_ids = model.generate(
                **encoding,
                max_new_tokens=512,
                do_sample=False
            )

        preds = processor.batch_decode(gen_ids, skip_special_tokens=True)
        for nm, text in zip(img_names, preds):
            flat_outputs[nm] = text

    return flat_outputs

if __name__ == "__main__":
    # (A) Load “processor” from the original base checkpoint,
    #     not from the fine-tuned directory. This ensures we get a valid
    #     TrOCRProcessor object (feature_extractor + tokenizer).
    print(f"[INFO] Loading processor from base TrOCR checkpoint: {BASE_TROCR_CHECKPOINT}")
    processor = TrOCRProcessor.from_pretrained(BASE_TROCR_CHECKPOINT)

    # (B) Load the fine-tuned model weights from your local folder:
    print(f"[INFO] Loading fine-tuned TrOCR model from: {TROCR_MODEL_DIR}")
    model     = VisionEncoderDecoderModel.from_pretrained(TROCR_MODEL_DIR).to(DEVICE)
    model.eval()

    # (C) Run on the validation set
    print("\n[INFO] → Performing TrOCR inference on VALID set …")
    val_map = run_trocr_inference(
        json_path = VALID_JSON,
        img_dir   = VALID_IMG_DIR,
        processor = processor,
        model     = model,
        device    = DEVICE,
        batch_size= 8
    )
    print(f"\n[INFO] → Writing {len(val_map)} entries to {OUT_VALID_RENDERED}")
    save_flat_dict(OUT_VALID_RENDERED, val_map)

    # (D) If you have a test set, do the same
    if os.path.exists(TEST_JSON) and os.path.isdir(TEST_IMG_DIR):
        print("\n[INFO] → Performing TrOCR inference on TEST set …")
        test_map = run_trocr_inference(
            json_path = TEST_JSON,
            img_dir   = TEST_IMG_DIR,
            processor = processor,
            model     = model,
            device    = DEVICE,
            batch_size= 8
        )
        print(f"\n[INFO] → Writing {len(test_map)} entries to {OUT_TEST_RENDERED}")
        save_flat_dict(OUT_TEST_RENDERED, test_map)

    print("\n[INFO] All done.")
