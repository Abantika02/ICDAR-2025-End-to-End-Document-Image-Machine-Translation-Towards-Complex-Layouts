# compute_bleu_with_ci_gemma.py
# Computes Chinese translation BLEU + bootstrap 95% CI for Gemma-3 -> MarianMT

import json
import numpy as np
import jieba
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction


# ─── 1) PATH CONFIGURATION ─────────────────────────────────────────────────────

GOLD_VAL_JSON = "/home/users/bose/COMPUTERVISION/Dataset/jsons/validset.json"

PREDICTED_VAL_JSON = "/home/users/bose/COMPUTERVISION/Abantika/translate/Output/Validation_Set/translated_reordered_Gemma_val.json"

MODEL_NAME = "Gemma-3 -> MarianMT"

N_BOOTSTRAP = 1000
SEED = 42


# ─── 2) LOAD JSON OR JSONL ─────────────────────────────────────────────────────

def load_json_or_jsonl(path: str):
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, list):
                return data
            if isinstance(data, dict):
                return [data]
            raise ValueError("Unexpected JSON format.")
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


# ─── 3) BLEU FUNCTIONS ─────────────────────────────────────────────────────────

def compute_corpus_bleu(references, hypotheses):
    smoothie = SmoothingFunction().method4
    return corpus_bleu(
        references,
        hypotheses,
        weights=(0.25, 0.25, 0.25, 0.25),
        smoothing_function=smoothie
    )


def bootstrap_bleu_ci(references, hypotheses, n_bootstrap=1000, seed=42):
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


# ─── 4) BUILD GOLD MAP ─────────────────────────────────────────────────────────

def build_gold_map(gold_path: str):
    gold_data = load_json_or_jsonl(gold_path)

    gold_map = {}
    skipped_gold = 0

    for entry in gold_data:
        if not isinstance(entry, dict):
            skipped_gold += 1
            continue

        img = entry.get("img_name")
        raw_ref_tokens = entry.get("doc_translation")

        if not isinstance(img, str):
            skipped_gold += 1
            continue

        if not isinstance(raw_ref_tokens, list):
            skipped_gold += 1
            continue

        ref_text = "".join(raw_ref_tokens)
        ref_tokens = list(jieba.cut(ref_text, cut_all=False))

        if len(ref_tokens) > 0:
            gold_map[img] = [ref_tokens]
        else:
            skipped_gold += 1

    return gold_map, skipped_gold


# ─── 5) MAIN ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    print("\n===== CONFIG =====")
    print(f"Model name: {MODEL_NAME}")
    print(f"Gold file : {GOLD_VAL_JSON}")
    print(f"Pred file : {PREDICTED_VAL_JSON}")
    print(f"Bootstrap : {N_BOOTSTRAP} samples, seed={SEED}")

    gold_map, skipped_gold = build_gold_map(GOLD_VAL_JSON)
    print(f"\nBuilt gold_map with {len(gold_map)} entries.")
    print(f"Skipped gold entries: {skipped_gold}")

    with open(PREDICTED_VAL_JSON, "r", encoding="utf-8") as f:
        pred_dict = json.load(f)

    if not isinstance(pred_dict, dict):
        raise ValueError("Prediction file must be a JSON dict mapping img_name -> prediction text.")

    print(f"Loaded {len(pred_dict)} predictions.")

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

        # IMPORTANT:
        # For Gemma, your original code used Jieba on the prediction string.
        # So we keep that here to reproduce the paper BLEU.
        hyp_tokens = list(jieba.cut(hyp_str, cut_all=False))

        if len(hyp_tokens) == 0:
            empty_predictions += 1
            continue

        all_references.append(refs)
        all_hypotheses.append(hyp_tokens)

    print(f"\nMatching examples used for BLEU: {len(all_hypotheses)}")
    print(f"Skipped predictions with no matching gold: {missing_gold}")
    print(f"Skipped empty predictions: {empty_predictions}")

    if len(all_hypotheses) == 0:
        raise ValueError("No matching examples found. Check img_name alignment.")

    bleu_score = compute_corpus_bleu(all_references, all_hypotheses)

    mean_bleu, ci_lower, ci_upper = bootstrap_bleu_ci(
        all_references,
        all_hypotheses,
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