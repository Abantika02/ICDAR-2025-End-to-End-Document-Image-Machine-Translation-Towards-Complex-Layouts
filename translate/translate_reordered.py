# translate_reordered.py

import json
import os
import torch
import jieba
from tqdm import tqdm
from transformers import MarianTokenizer, MarianMTModel

# ─── CONFIGURE PATHS ────────────────────────────────────────────────────────────

# Where your 75-epoch fine-tuned model is saved
MODEL_DIR = "./finetuned_opus_en_zh"   # ← adjust if needed

# “Reordered” validation JSON: a dict { image_name → English text }
REORDERED_VAL_JSON = "/home/hpc/iwi5/iwi5294h/Abantika/end_to_end_deepseekocrv2/preds/deepseek_ocr2_valid_en_v2.json"

# “Reordered” test JSON: same format, but no gold translation
REORDERED_TEST_JSON = "/home/hpc/iwi5/iwi5294h/Abantika/end_to_end_deepseekocrv2/preds/deepseek_ocr2_test_en_v2.json"

# Where to save the segmented translations
OUT_TRANSLATED_VAL  = "/home/hpc/iwi5/iwi5294h/Abantika/end_to_end_deepseekocrv2/preds/translated_reordered_deepseek_ocr2_val.json"
OUT_TRANSLATED_TEST = "/home/hpc/iwi5/iwi5294h/Abantika/end_to_end_deepseekocrv2/preds/translated_reordered_deepseek_ocr2_test.json"

# Generation settings
BATCH_SIZE = 32     # Reduce if GPU memory is tight
MAX_LENGTH = 512
NUM_BEAMS  = 5

device = "cuda" if torch.cuda.is_available() else "cpu"


# ─── UTILITY: LOAD A SINGLE JSON DICT ────────────────────────────────────────────

def load_dict_json(path: str) -> dict:
    """
    Load a JSON file that is a single top-level dictionary.
    If the file isn’t valid JSON or not a dict, this will error.
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError(f"{path} must be a JSON dict, got {type(data)}.")
        return data


# ─── TRANSLATION FUNCTION (with Jieba segmentation) ─────────────────────────────

def translate_dict(input_path: str, output_path: str):
    """
    - Reads `input_path`, which must be a JSON dict mapping:
         "image_name.png" → "English text …"
    - Translates each English text into Chinese in batches
      and then word-segments via jieba, producing:
         "image_name.png" → "space-separated Chinese tokens"
    - Saves that as a pretty-printed JSON to `output_path`.
    """
    data_dict = load_dict_json(input_path)
    print(f"Loaded {len(data_dict)} entries from {input_path}")

    image_names = list(data_dict.keys())
    src_texts   = [data_dict[img] for img in image_names]

    translated = {}
    num_batches = (len(src_texts) + BATCH_SIZE - 1) // BATCH_SIZE

    for i in tqdm(range(num_batches), desc=f"Translating → {os.path.basename(output_path)}"):
        start = i * BATCH_SIZE
        end   = min((i + 1) * BATCH_SIZE, len(src_texts))
        batch_src  = src_texts[start:end]
        batch_imgs = image_names[start:end]

        enc = tokenizer(
            batch_src,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH
        ).to(device)

        with torch.no_grad():
            gen_ids = model.generate(
                **enc,
                max_length=MAX_LENGTH,
                num_beams=NUM_BEAMS,
                early_stopping=True
            )

        for img, g in zip(batch_imgs, gen_ids):
            raw_pred = tokenizer.decode(g, skip_special_tokens=True)

            # ── RUN JIEBA SEGMENTATION ON raw_pred ─────────────────────────
            tokens = list(jieba.cut(raw_pred, cut_all=False))
            segmented = " ".join(tokens)

            translated[img] = segmented

    # Save the segmented dict
    with open(output_path, "w", encoding="utf-8") as fout:
        json.dump(translated, fout, ensure_ascii=False, indent=2)

    print(f"Wrote {len(translated)} segmented translations to {output_path}\n")


# ─── MAIN ENTRYPOINT ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Loading fine-tuned model from", MODEL_DIR)
    tokenizer = MarianTokenizer.from_pretrained(MODEL_DIR)
    model     = MarianMTModel.from_pretrained(MODEL_DIR).to(device)
    model.eval()
    if device == "cuda":
        model = model.half()   # use FP16 for faster generation on GPU

    # Translate the reordered validation set (with jieba segmentation)
    translate_dict(REORDERED_VAL_JSON, OUT_TRANSLATED_VAL)

    # Translate the reordered test set (with jieba segmentation)
    translate_dict(REORDERED_TEST_JSON, OUT_TRANSLATED_TEST)
