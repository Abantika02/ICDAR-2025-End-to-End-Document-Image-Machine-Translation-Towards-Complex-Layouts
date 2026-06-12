# bleu_score_phase1.py
#
# NLTK BLEU for DeepSeek reorder phase (English reorder vs gold ordered_src_doc)
# - Robust loader (JSON / JSONL / concatenated JSON objects)
# - Regex tokenization (no punkt dependency)
# - Corpus BLEU-1..4 + smoothed BLEU-4
# - Avg sentence BLEU-4 (smoothed)
# - Debug samples + worst examples
#
# Expected prediction format:
#   { "img_name.png": "reordered english text", ... }

import json
import os
import re
from statistics import mean
from typing import Dict, List, Any

from nltk.translate.bleu_score import corpus_bleu, sentence_bleu, SmoothingFunction

# ============================================================
# CONFIG (edit these paths)
# ============================================================
VALID_JSON = "/home/vault/iwi5/iwi5294h/data_ocr/Dataset/jsons/validset.json"

# DeepSeek reorder predictions JSON:
# expected format: { "img_name.png": "reordered english text", ... }
PRED_REORDER_JSON = "/home/hpc/iwi5/iwi5294h/Abantika/end_to_end_deepseekocrv2/preds/deepseek_ocr2_valid_en_v2.json"

# Optional debug
PRINT_WORST = 10       # set 0 to disable
DEBUG_SAMPLES = 3      # set 0 to disable


# ============================================================
# LOADER HELPERS
# ============================================================
def load_json_or_jsonl(path: str):
    """
    Robust loader for:
      - JSON array
      - JSON dict
      - JSONL (one object per line)
      - concatenated JSON objects (possibly multiline)
    """
    with open(path, "r", encoding="utf-8") as f:
        txt = f.read()

    txt_stripped = txt.strip()
    if not txt_stripped:
        raise ValueError(f"Empty file: {path}")

    # 1) Try normal JSON first (array/dict)
    try:
        return json.loads(txt_stripped)
    except json.JSONDecodeError:
        pass

    # 2) Try JSONL line-by-line (safe skip malformed lines)
    out = []
    bad_lines = 0
    for i, line in enumerate(txt.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            bad_lines += 1

    # If JSONL worked reasonably, return it
    if out:
        if bad_lines > 0:
            print(f"Warning: skipped {bad_lines} malformed JSONL lines in {path}")
        return out

    # 3) Fallback: parse concatenated/multiline JSON objects using raw_decode
    decoder = json.JSONDecoder()
    idx = 0
    n = len(txt)
    objs = []

    while idx < n:
        # skip whitespace/newlines
        while idx < n and txt[idx].isspace():
            idx += 1
        if idx >= n:
            break

        try:
            obj, end = decoder.raw_decode(txt, idx)
            objs.append(obj)
            idx = end
        except json.JSONDecodeError:
            # move forward to next probable JSON object start
            next_obj = txt.find("{", idx + 1)
            next_arr = txt.find("[", idx + 1)
            candidates = [p for p in (next_obj, next_arr) if p != -1]
            if not candidates:
                break
            idx = min(candidates)

    if objs:
        # If exactly one object, return object directly; otherwise list
        return objs[0] if len(objs) == 1 else objs

    raise ValueError(f"Could not parse file as JSON / JSONL / concatenated JSON: {path}")


# ============================================================
# NORMALIZATION + TOKENIZATION (English reorder stage)
# ============================================================
_ws_re = re.compile(r"\s+")

def normalize_reorder_text(s: str) -> str:
    """
    Mild normalization for English OCR/reorder text before BLEU:
    - strip wrapping quotes
    - normalize whitespace
    - keep case-insensitive comparison via lower() later
    """
    s = (s or "").strip()
    if not s:
        return ""

    # remove wrapping quotes like "\"...\"" or '"..."'
    if len(s) >= 2 and ((s[0] == '"' and s[-1] == '"') or (s[0] == "'" and s[-1] == "'")):
        s = s[1:-1].strip()

    # unescape common escaped quotes / newlines
    s = s.replace('\\"', '"').replace("\\n", "\n").replace("\\t", "\t")

    # collapse whitespace
    s = _ws_re.sub(" ", s).strip()
    return s


def simple_en_tokenize(s: str) -> List[str]:
    """
    Regex tokenizer (no punkt dependency):
    - words (including apostrophes)
    - numbers / decimals / percentages
    - punctuation as separate tokens
    """
    s = normalize_reorder_text(s).lower()
    if not s:
        return []

    # Example tokens: words, 2021, 14, %, punctuation, parentheses
    tokens = re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)?|[%$€£]+|[^\w\s]", s, flags=re.IGNORECASE)
    return tokens


# ============================================================
# BUILD GOLD FROM VALIDSET
# ============================================================
def build_gold_reorder_map(valid_data: List[Dict[str, Any]]) -> Dict[str, List[str]]:
    """
    img_name -> tokenized gold reorder text
    Gold text comes from ordered_src_doc joined by spaces.
    """
    gold_map: Dict[str, List[str]] = {}
    skipped = 0

    for item in valid_data:
        if not isinstance(item, dict):
            skipped += 1
            continue

        img = item.get("img_name")
        ordered = item.get("ordered_src_doc")

        if not isinstance(img, str) or not img:
            skipped += 1
            continue

        if not isinstance(ordered, list) or not ordered:
            skipped += 1
            continue

        ordered_words = [w for w in ordered if isinstance(w, str) and w.strip()]
        if not ordered_words:
            skipped += 1
            continue

        gold_text = " ".join(ordered_words)
        gold_tokens = simple_en_tokenize(gold_text)
        if not gold_tokens:
            skipped += 1
            continue

        gold_map[img] = gold_tokens

    print(f"Built gold reorder map with {len(gold_map)} entries from {VALID_JSON}")
    if skipped:
        print(f"Skipped {skipped} invalid gold entries")

    return gold_map


# ============================================================
# BLEU COMPUTATION
# ============================================================
def compute_reorder_bleu(
    gold_map: Dict[str, List[str]],
    pred_dict: Dict[str, str],
    print_worst: int = 0,
    debug_samples: int = 0,
):
    chencherry = SmoothingFunction()

    all_refs = []
    all_hyps = []
    per_sent_scores = []

    empty_preds = 0
    no_gold_match = 0
    non_string_preds = 0

    gold_lens = []
    hyp_lens = []

    for img, pred_text in pred_dict.items():
        if img not in gold_map:
            no_gold_match += 1
            continue

        if not isinstance(pred_text, str):
            non_string_preds += 1
            continue

        hyp_tokens = simple_en_tokenize(pred_text)
        if not hyp_tokens:
            empty_preds += 1
            continue

        ref_tokens = gold_map[img]

        all_refs.append([ref_tokens])   # corpus_bleu expects list-of-lists
        all_hyps.append(hyp_tokens)

        gold_lens.append(len(ref_tokens))
        hyp_lens.append(len(hyp_tokens))

        s_bleu4 = sentence_bleu(
            [ref_tokens],
            hyp_tokens,
            weights=(0.25, 0.25, 0.25, 0.25),
            smoothing_function=chencherry.method1,
        )
        per_sent_scores.append((img, s_bleu4, ref_tokens, hyp_tokens))

    print(f"Loaded predictions: {len(pred_dict)}")
    print(f"Matched examples (non-empty + found in gold): {len(all_hyps)}")
    print(f"Preds with no gold match: {no_gold_match}")
    print(f"Non-string preds skipped: {non_string_preds}")
    print(f"Empty preds skipped (after tokenization): {empty_preds}")

    if not all_hyps:
        print("No valid matched predictions to score.")
        return

    print(f"Gold token length: mean={mean(gold_lens):.1f}, min={min(gold_lens)}, max={max(gold_lens)}")
    print(f"Hyp  token length: mean={mean(hyp_lens):.1f}, min={min(hyp_lens)}, max={max(hyp_lens)}")

    # Corpus BLEU (report these)
    bleu1 = corpus_bleu(all_refs, all_hyps, weights=(1.0, 0, 0, 0))
    bleu2 = corpus_bleu(all_refs, all_hyps, weights=(0.5, 0.5, 0, 0))
    bleu3 = corpus_bleu(all_refs, all_hyps, weights=(1/3, 1/3, 1/3, 0))
    bleu4 = corpus_bleu(all_refs, all_hyps, weights=(0.25, 0.25, 0.25, 0.25))
    bleu4_s = corpus_bleu(
        all_refs,
        all_hyps,
        weights=(0.25, 0.25, 0.25, 0.25),
        smoothing_function=chencherry.method1,
    )

    avg_sent_bleu4 = mean([x[1] for x in per_sent_scores]) if per_sent_scores else 0.0

    print("\n" + "=" * 64)
    print("REORDER BLEU (NLTK)")
    print("=" * 64)
    print(f"Corpus BLEU-1             = {bleu1 * 100:.2f}")
    print(f"Corpus BLEU-2             = {bleu2 * 100:.2f}")
    print(f"Corpus BLEU-3             = {bleu3 * 100:.2f}")
    print(f"Corpus BLEU-4             = {bleu4 * 100:.2f}")
    print(f"Corpus BLEU-4 (smoothed)  = {bleu4_s * 100:.2f}")
    print(f"Avg sentence BLEU-4 (sm.) = {avg_sent_bleu4 * 100:.2f}")
    print("=" * 64)

    # Debug samples
    if debug_samples > 0 and per_sent_scores:
        print("\nSample predictions:")
        for img, s_bleu4, ref_toks, hyp_toks in per_sent_scores[:min(debug_samples, len(per_sent_scores))]:
            print("-" * 80)
            print(f"IMG: {img}")
            print(f"sBLEU-4(sm): {s_bleu4*100:.2f}")
            print("REF[:200]:", " ".join(ref_toks)[:200])
            print("HYP[:200]:", " ".join(hyp_toks)[:200])

    # Worst examples
    if print_worst > 0 and per_sent_scores:
        print("\nWorst examples (sentence BLEU-4 smoothed):")
        per_sent_scores_sorted = sorted(per_sent_scores, key=lambda x: x[1])
        for img, s_bleu4, ref_toks, hyp_toks in per_sent_scores_sorted[:min(print_worst, len(per_sent_scores_sorted))]:
            print("-" * 80)
            print(f"IMG: {img}")
            print(f"sBLEU-4(sm): {s_bleu4*100:.2f}")
            print("REF[:250]:", " ".join(ref_toks)[:250])
            print("HYP[:250]:", " ".join(hyp_toks)[:250])


# ============================================================
# MAIN
# ============================================================
def main():
    valid_data = load_json_or_jsonl(VALID_JSON)
    if not isinstance(valid_data, list):
        raise ValueError(f"Expected validset as list/JSONL, got: {type(valid_data)}")

    pred_data = load_json_or_jsonl(PRED_REORDER_JSON)
    if not isinstance(pred_data, dict):
        raise ValueError(
            f"Expected prediction JSON as dict {{img_name: text}}, got: {type(pred_data)}"
        )

    gold_map = build_gold_reorder_map(valid_data)
    compute_reorder_bleu(
        gold_map,
        pred_data,
        print_worst=PRINT_WORST,
        debug_samples=DEBUG_SAMPLES,
    )


if __name__ == "__main__":
    main()