# compute_bleu_nltk_better.py
#
# NLTK BLEU for your dataset (gold doc_translation is token list, mostly char-level).
# Improvements:
# - strong normalization (unicode/punctuation canonicalization)
# - char-level tokenization aligned to gold
# - smoothing (method1)
# - length ratio + brevity penalty diagnostic
# - optional worst-case debug output
#
# Usage:
#   python compute_bleu_nltk_better.py
#
# Optional env:
#   DEBUG_SAMPLES=5         # print N random comparisons
#   PRINT_WORST=10          # print N worst BLEU examples (slow-ish but ok for 1000)

import os
import json
import re
import random
import unicodedata
from statistics import mean
from nltk.translate.bleu_score import corpus_bleu, sentence_bleu, SmoothingFunction

GOLD_VAL_JSON = "/home/vault/iwi5/iwi5294h/data_ocr/Dataset/jsons/validset.json"
PREDICTED_VAL_JSON = "/home/hpc/iwi5/iwi5294h/Abantika/end_to_end_deepseekocrv2/preds/deepseek_ocr2_valid_zh_v2.json"

# ---------- loader ----------
def load_json_or_jsonl(path: str):
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, list):
                return data
            raise ValueError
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

# ---------- normalization ----------
_ws_re = re.compile(r"\s+")
# map common full-width punctuation to ASCII equivalents
PUNCT_MAP = str.maketrans({
    "（": "(", "）": ")",
    "【": "[", "】": "]",
    "｛": "{", "｝": "}",
    "％": "%", "，": ",", "。": ".", "：": ":", "；": ";",
    "！": "!", "？": "?",
    "“": '"', "”": '"', "‘": "'", "’": "'",
    "—": "-", "–": "-", "-": "-", "−": "-",
    "…": "...",
})

def normalize_text(s: str) -> str:
    """
    Canonicalize text to reduce cosmetic mismatches:
    - NFKC unicode normalization (full-width digits/letters normalize)
    - map common Chinese punctuation to ASCII
    - remove all whitespace (newlines/spaces/tabs)
    - remove zero-width spaces
    """
    s = (s or "").strip()
    if not s:
        return ""
    s = unicodedata.normalize("NFKC", s)
    s = s.translate(PUNCT_MAP)
    s = s.replace("\u200b", "").replace("\ufeff", "")  # zero-width & BOM
    s = _ws_re.sub("", s)  # remove whitespace entirely (best for Chinese)
    return s

def gold_tokens(entry):
    """Use gold doc_translation list as-is (after normalizing each token)."""
    ref = entry.get("doc_translation")
    if not isinstance(ref, list) or not ref:
        return None
    toks = []
    for t in ref:
        if not isinstance(t, str) or t == "":
            continue
        nt = normalize_text(t)
        if nt:
            toks.append(nt)
    return toks if toks else None

def pred_tokens(pred_str: str):
    """Normalize then return character-level tokens to match gold granularity."""
    s = normalize_text(pred_str)
    if not s:
        return []
    return list(s)

# ---------- diagnostics ----------
def brevity_penalty(c, r):
    # BLEU BP = 1 if c > r else exp(1 - r/c)
    if c == 0:
        return 0.0
    if c > r:
        return 1.0
    return pow(2.718281828, 1.0 - (r / c))

if __name__ == "__main__":
    DEBUG_SAMPLES = int(os.environ.get("DEBUG_SAMPLES", "0"))
    PRINT_WORST = int(os.environ.get("PRINT_WORST", "0"))

    gold_data = load_json_or_jsonl(GOLD_VAL_JSON)
    with open(PREDICTED_VAL_JSON, "r", encoding="utf-8") as f:
        pred_dict = json.load(f)

    # Build gold map
    gold_map = {}
    gold_lens = []
    skipped = 0
    for e in gold_data:
        if not isinstance(e, dict):
            skipped += 1
            continue
        img = e.get("img_name")
        if not isinstance(img, str) or not img:
            skipped += 1
            continue
        ref_toks = gold_tokens(e)
        if ref_toks is None:
            skipped += 1
            continue
        gold_map[img] = [ref_toks]  # list-of-lists for corpus_bleu
        gold_lens.append(len(ref_toks))

    print(f"Built gold_map with {len(gold_map)} entries from {GOLD_VAL_JSON}")
    if skipped:
        print(f"Skipped {skipped} gold entries")

    # Align
    all_refs = []
    all_hyps = []
    hyp_lens = []

    for img, hyp_str in pred_dict.items():
        if img not in gold_map:
            continue
        hyp_toks = pred_tokens(hyp_str)
        if not hyp_toks:
            continue
        all_refs.append(gold_map[img])
        all_hyps.append(hyp_toks)
        hyp_lens.append(len(hyp_toks))

    print(f"Matched examples: {len(all_hyps)}")
    print(f"Gold token length: mean={mean(gold_lens):.1f}, min={min(gold_lens)}, max={max(gold_lens)}")
    if hyp_lens:
        print(f"Hyp token length:  mean={mean(hyp_lens):.1f}, min={min(hyp_lens)}, max={max(hyp_lens)}")

    # Corpus-level BP diagnostic (approx using total lengths)
    total_ref_len = sum(len(r[0]) for r in all_refs)
    total_hyp_len = sum(len(h) for h in all_hyps)
    bp = brevity_penalty(total_hyp_len, total_ref_len)
    ratio = (total_hyp_len / total_ref_len) if total_ref_len else 0.0
    print(f"Length ratio (hyp/ref) = {ratio:.3f} | Brevity Penalty ≈ {bp:.3f}")

    # BLEU scores
    bleu1 = corpus_bleu(all_refs, all_hyps, weights=(1.0, 0, 0, 0))
    bleu2 = corpus_bleu(all_refs, all_hyps, weights=(0.5, 0.5, 0, 0))
    bleu3 = corpus_bleu(all_refs, all_hyps, weights=(1/3, 1/3, 1/3, 0))
    bleu4 = corpus_bleu(all_refs, all_hyps, weights=(0.25, 0.25, 0.25, 0.25))

    chencherry = SmoothingFunction()
    bleu4_s = corpus_bleu(
        all_refs, all_hyps,
        weights=(0.25, 0.25, 0.25, 0.25),
        smoothing_function=chencherry.method1
    )

    print("\n" + "=" * 60)
    print(f"BLEU-1 = {bleu1 * 100:.2f}")
    print(f"BLEU-2 = {bleu2 * 100:.2f}")
    print(f"BLEU-3 = {bleu3 * 100:.2f}")
    print(f"BLEU-4 = {bleu4 * 100:.2f}")
    print(f"BLEU-4 (smoothed) = {bleu4_s * 100:.2f}")
    print("=" * 60 + "\n")

    # Random debug samples
    if DEBUG_SAMPLES > 0:
        print("=" * 80)
        print(f"DEBUG_SAMPLES={DEBUG_SAMPLES}")
        print("=" * 80)
        imgs = [img for img in pred_dict.keys() if img in gold_map]
        for img in random.sample(imgs, min(DEBUG_SAMPLES, len(imgs))):
            ref = gold_map[img][0]
            hyp_raw = pred_dict.get(img, "")
            hyp = pred_tokens(hyp_raw)

            print("\n" + "-" * 80)
            print("IMG:", img)
            print("REF[:200]:", "".join(ref)[:200])
            print("HYP[:200]:", normalize_text(hyp_raw)[:200])
            print("lens:", len(ref), len(hyp))

    # Worst-case debug (slow because sentence BLEU per item)
    if PRINT_WORST > 0:
        print("=" * 80)
        print(f"WORST {PRINT_WORST} EXAMPLES (sentence BLEU-4 smoothed)")
        print("=" * 80)
        ch = SmoothingFunction()
        scored = []
        for (refs, hyp), (img, hyp_raw) in zip(all_refs, all_hyps, [(k, pred_dict[k]) for k in pred_dict if k in gold_map]):
            s = sentence_bleu(refs, hyp, weights=(0.25,0.25,0.25,0.25), smoothing_function=ch.method1)
            scored.append((s, img, refs[0], normalize_text(hyp_raw)))
        scored.sort(key=lambda x: x[0])
        for s, img, ref_tok, hyp_norm in scored[:PRINT_WORST]:
            print("\n" + "-" * 80)
            print("IMG:", img, "| sBLEU:", f"{s*100:.2f}")
            print("REF[:200]:", "".join(ref_tok)[:200])
            print("HYP[:200]:", hyp_norm[:200])