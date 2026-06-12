import os
import json
import sacrebleu

# -----------------------------
# PATHS (EDIT IF NEEDED)
# -----------------------------
PRED_JSON = "/home/hpc/iwi5/iwi5294h/Abantika/end_to_end_mistral/preds/mistral_e2e_valid_zh.json"
VALID_JSON = "/home/vault/iwi5/iwi5294h/data_ocr/Dataset/jsons/validset.json"
OUT_SCORE_TXT = "/home/hpc/iwi5/iwi5294h/Abantika/end_to_end_mistral/scores/bleu_mistral_e2e_valid.txt"

# Put the correct GT key here once you confirm it
# common: "tgt", "target", "zh", "tgt_text"
GT_KEYS_TO_TRY = ["tgt", "target", "zh", "tgt_text", "translation_zh", "tgt_sentence"]


def load_ndjson(path):
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def extract_gt(item):
    for k in GT_KEYS_TO_TRY:
        if k in item and isinstance(item[k], str) and item[k].strip():
            return item[k].strip()

    if "tgt_word_list" in item and isinstance(item["tgt_word_list"], list):
        return " ".join(item["tgt_word_list"]).strip()

    return None


def main():
    preds = json.load(open(PRED_JSON, "r", encoding="utf-8"))
    valid = load_ndjson(VALID_JSON)

    gt_map = {}
    missing_gt = 0
    for it in valid:
        img = it.get("img_name")
        if not img:
            continue
        gt = extract_gt(it)
        if gt is None:
            missing_gt += 1
            continue
        gt_map[img] = gt

    y_pred = []
    y_ref = []

    for img_name, pred_text in preds.items():
        if img_name in gt_map:
            y_pred.append((pred_text or "").strip())
            y_ref.append(gt_map[img_name])

    if len(y_pred) == 0:
        raise RuntimeError(
            "No matches between predictions and validation GT.\n"
            "Most likely your GT key is different. Print valid JSON keys and update GT_KEYS_TO_TRY."
        )

    bleu = sacrebleu.corpus_bleu(y_pred, [y_ref])

    os.makedirs(os.path.dirname(OUT_SCORE_TXT), exist_ok=True)
    with open(OUT_SCORE_TXT, "w", encoding="utf-8") as f:
        f.write(f"Docs used: {len(y_pred)}\n")
        f.write(f"Missing GT docs: {missing_gt}\n")
        f.write(f"BLEU: {bleu.score:.4f}\n")
        f.write(str(bleu) + "\n")

    print("✅ BLEU computed")
    print(f"Docs used: {len(y_pred)}")
    print(f"BLEU: {bleu.score:.4f}")
    print(f"Saved: {OUT_SCORE_TXT}")


if __name__ == "__main__":
    main()
