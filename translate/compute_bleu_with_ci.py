# compute_bleu_with_ci.py
# Computes Chinese translation BLEU + bootstrap 95% confidence interval.
# Current model: LM3-T5-V2 -> MarianMT

import json
import numpy as np
import jieba
from nltk.translate.bleu_score import corpus_bleu


# ─── 1) PATH CONFIGURATION ─────────────────────────────────────────────────────

# Gold validation JSON
GOLD_VAL_JSON = "/home/users/bose/COMPUTERVISION/Dataset/jsons/validset.json"

PREDICTED_VAL_JSON = "/home/users/bose/COMPUTERVISION/Abantika/end_to_end_deepseekocrv2/preds/translated_reordered_deepseek_ocr2_val.json"
MODEL_NAME = "DeepSeek-OCR-2 -> MarianMT"

# Bootstrap settings
N_BOOTSTRAP = 1000
SEED = 42


# ─── 2) UTILITY TO LOAD JSON OR JSONL ──────────────────────────────────────────

def load_json_or_jsonl(path: str):
    """
    Load a JSON array or JSONL file.
    Returns a list of dictionaries.
    """
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, list):
                return data
            raise ValueError("Expected a JSON array at the top level.")
    except (json.JSONDecodeError, ValueError):
        objs = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    objs.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return objs


# ─── 3) BLEU FUNCTION ──────────────────────────────────────────────────────────

def compute_corpus_bleu(references, hypotheses):
    """
    Compute corpus-level BLEU-4.
    references: list of [[ref_tokens]]
    hypotheses: list of [hyp_tokens]
    """
    return corpus_bleu(
        references,
        hypotheses,
        weights=(0.25, 0.25, 0.25, 0.25)
    )


# ─── 4) BOOTSTRAP CONFIDENCE INTERVAL ──────────────────────────────────────────

def bootstrap_bleu_ci(references, hypotheses, n_bootstrap=1000, seed=42):
    """
    Bootstrap confidence interval for corpus BLEU.
    Resamples validation examples with replacement.

    Important:
    This estimates evaluation-set variability.
    It does NOT estimate training-seed variability.
    """
    rng = np.random.default_rng(seed)
    n = len(hypotheses)
    scores = []

    for _ in range(n_bootstrap):
        indices = rng.choice(n, size=n, replace=True)

        sampled_refs = [references[i] for i in indices]
        sampled_hyps = [hypotheses[i] for i in indices]

        score = compute_corpus_bleu(sampled_refs, sampled_hyps)
        scores.append(score)

    mean_score = float(np.mean(scores))
    lower = float(np.percentile(scores, 2.5))
    upper = float(np.percentile(scores, 97.5))

    return mean_score, lower, upper


# ─── 5) BUILD GOLD MAP ─────────────────────────────────────────────────────────

def build_gold_map(gold_path: str):
    """
    Build img_name -> [[reference_tokens]] from validset.json.

    Expected each item:
      - img_name
      - doc_translation: list of Chinese tokens/subwords/characters
    """
    gold_data = load_json_or_jsonl(gold_path)

    if not isinstance(gold_data, list):
        raise ValueError(f"{gold_path} could not be loaded as a list of dicts.")

    gold_map = {}

    for entry in gold_data:
        if not isinstance(entry, dict):
            continue

        img = entry.get("img_name")
        raw_ref_tokens = entry.get("doc_translation")

        if not (isinstance(img, str) and isinstance(raw_ref_tokens, list)):
            continue

        # Join raw Chinese tokens, then segment using Jieba
        ref_text = "".join(raw_ref_tokens)
        ref_tokens = list(jieba.cut(ref_text, cut_all=False))

        # corpus_bleu expects list of reference token lists
        gold_map[img] = [ref_tokens]

    return gold_map


# ─── 6) LOAD PREDICTIONS ───────────────────────────────────────────────────────

def load_predictions(pred_path: str):
    """
    Load prediction file.

    Expected format:
    {
        "image_name.png": "space-separated Chinese prediction",
        ...
    }
    """
    with open(pred_path, "r", encoding="utf-8") as f:
        pred_dict = json.load(f)

    if not isinstance(pred_dict, dict):
        raise ValueError(
            f"{pred_path} must be a JSON dict mapping img_name -> pred_text."
        )

    return pred_dict


# ─── 7) ALIGN GOLD AND PREDICTIONS ─────────────────────────────────────────────

def align_predictions_with_gold(pred_dict, gold_map):
    """
    Align predictions and gold references by img_name.
    Hypothesis tokens are split by whitespace because predictions are expected
    to already be space-separated Chinese text.
    """
    all_references = []
    all_hypotheses = []

    missing_gold = 0
    empty_predictions = 0

    for img, hyp_str in pred_dict.items():
        if img not in gold_map:
            missing_gold += 1
            continue

        if not isinstance(hyp_str, str) or not hyp_str.strip():
            empty_predictions += 1
            continue

        refs = gold_map[img]
        hyp_tokens = hyp_str.split()

        all_references.append(refs)
        all_hypotheses.append(hyp_tokens)

    return all_references, all_hypotheses, missing_gold, empty_predictions


# ─── 8) MAIN ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    print("\n===== CONFIG =====")
    print(f"Model name: {MODEL_NAME}")
    print(f"Gold file : {GOLD_VAL_JSON}")
    print(f"Pred file : {PREDICTED_VAL_JSON}")
    print(f"Bootstrap : {N_BOOTSTRAP} samples, seed={SEED}")

    # Load gold references
    gold_map = build_gold_map(GOLD_VAL_JSON)
    print(f"\nBuilt gold_map with {len(gold_map)} entries.")

    # Load predictions
    pred_dict = load_predictions(PREDICTED_VAL_JSON)
    print(f"Loaded {len(pred_dict)} predictions.")

    # Align by image name
    references, hypotheses, missing_gold, empty_predictions = align_predictions_with_gold(
        pred_dict,
        gold_map
    )

    print(f"\nMatching examples used for BLEU: {len(hypotheses)}")
    print(f"Skipped predictions with no matching gold: {missing_gold}")
    print(f"Skipped empty predictions: {empty_predictions}")

    if len(hypotheses) == 0:
        raise ValueError(
            "No matching examples found. Check img_name alignment between prediction and gold files."
        )

    # Normal corpus BLEU
    bleu_score = compute_corpus_bleu(references, hypotheses)

    # Bootstrap CI
    mean_bleu, ci_lower, ci_upper = bootstrap_bleu_ci(
        references,
        hypotheses,
        n_bootstrap=N_BOOTSTRAP,
        seed=SEED
    )

    print("\n===== BLEU RESULTS =====")
    print(f"{MODEL_NAME}")
    print(f"Validation BLEU      = {bleu_score * 100:.2f}")
    print(f"Bootstrap mean BLEU  = {mean_bleu * 100:.2f}")
    print(f"95% Bootstrap CI     = [{ci_lower * 100:.2f}, {ci_upper * 100:.2f}]")

    print("\n===== DECIMAL FORMAT FOR PAPER / REBUTTAL =====")
    print(
        f"{MODEL_NAME}: BLEU = {bleu_score:.4f}, "
        f"95% CI = [{ci_lower:.4f}, {ci_upper:.4f}]"
    )