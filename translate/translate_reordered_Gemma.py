# translate_reordered_Gemma.py

import json
import os
import torch
import jieba
from tqdm import tqdm
from transformers import MarianTokenizer, MarianMTModel

# ─── CONFIGURE PATHS ────────────────────────────────────────────────────────────

# Where your 75‐epoch fine‐tuned model is saved:
MODEL_DIR = "./finetuned_opus_en_zh"   # ← adjust if needed

# “Reordered” validation JSON (one file)
REORDERED_VAL_JSON  = "/home/hpc/iwi5/iwi5294h/Abantika/reorder/Gemma/Output/extracted_texts_validset.json"

# “Reordered” test JSONs: four separate batches
REORDERED_TEST_JSONS = [
    "/home/hpc/iwi5/iwi5294h/Abantika/reorder/Gemma/Output/Test_Output/extracted_texts_batch1.json",
    "/home/hpc/iwi5/iwi5294h/Abantika/reorder/Gemma/Output/Test_Output/extracted_texts_batch2.json",
    "/home/hpc/iwi5/iwi5294h/Abantika/reorder/Gemma/Output/Test_Output/extracted_texts_batch3.json",
    "/home/hpc/iwi5/iwi5294h/Abantika/reorder/Gemma/Output/Test_Output/extracted_texts_batch4.json",
]

# Parallel list of where to save their segmented outputs
OUT_TRANSLATED_TESTS = [
    "./Output/Test_Set/translated_reordered_Gemma_test_batch1.json",
    "./Output/Test_Set/translated_reordered_Gemma_test_batch2.json",
    "./Output/Test_Set/translated_reordered_Gemma_test_batch3.json",
    "./Output/Test_Set/translated_reordered_Gemma_test_batch4.json",
]

# Where to save the segmented validation output:
OUT_TRANSLATED_VAL = "./Output/Validation_Set/translated_reordered_Gemma_val.json"

# Generation settings
BATCH_SIZE = 32     # Reduce if GPU memory is tight
MAX_LENGTH = 512
NUM_BEAMS  = 5

device = "cuda" if torch.cuda.is_available() else "cpu"


# ─── UTILITY: LOAD A JSON DICT OR JSONL → RETURNS A SINGLE PYTHON DICT ─────────────

def load_dict_json_or_jsonl(path: str) -> dict:
    """
    Attempt to load `path` as a single JSON dict.
    If that fails (JSONDecodeError or not a dict), treat it as JSONL:
      - Each nonempty line is one JSON object (a dict mapping image_name → English text).
      - Merge those one-key dicts into a single combined dict.
    Returns a dict { image_name: English text, … }.
    """
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            if not isinstance(data, dict):
                raise ValueError("Not a top-level dict.")
            return data
    except (json.JSONDecodeError, ValueError):
        combined = {}
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    if isinstance(obj, dict):
                        combined.update(obj)
                except json.JSONDecodeError:
                    continue
        return combined


# ─── TRANSLATION FUNCTION (with Jieba segmentation) ─────────────────────────────

def translate_dict(input_path: str, output_path: str):
    """
    - Reads `input_path`, which may be:
         • a JSON dict mapping {"image_name.png": "English text", …}, or
         • a JSONL where each line is {"image_name.png": "English text"}.
    - Produces one combined Python dict of all entries.
    - Translates each English text into Chinese in batches,
      then word-segments via jieba, producing:
         "image_name.png" → "space-separated Chinese tokens"
    - Saves that as pretty-printed JSON to `output_path`.
    """
    data_dict = load_dict_json_or_jsonl(input_path)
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

    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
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

    # 1) Translate the reordered validation set
    translate_dict(REORDERED_VAL_JSON, OUT_TRANSLATED_VAL)

    # 2) Translate each of the four reordered test batches
    for inp, outp in zip(REORDERED_TEST_JSONS, OUT_TRANSLATED_TESTS):
        translate_dict(inp, outp)
