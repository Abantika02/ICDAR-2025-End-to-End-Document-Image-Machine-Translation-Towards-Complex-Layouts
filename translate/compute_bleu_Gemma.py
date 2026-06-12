# debug_compute_bleu.py

import json
import jieba
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction

# ─── 1) PATH CONFIGURATION ─────────────────────────────────────────────────────

# 1A) Gold validation JSON: a JSON array (or JSONL) of dicts, each with "img_name" and "doc_translation"
GOLD_VAL_JSON = "/home/vault/iwi5/iwi5294h/data_ocr/Dataset/jsons/validset.json"

# 1B) Predicted translations: a single dict { img_name → "space-separated Chinese string" }
PREDICTED_VAL_JSON = "./Output/Validation_Set/translated_reordered_Gemma_val.json"


# ─── 2) load_gold() with JSONL fallback ───────────────────────────────────────────

def load_gold(path: str):
    """
    Try to load path as a single JSON list. If that fails (JSONDecodeError or not a list),
    fall back to parsing it line-by-line (JSONL). Returns a Python list of dicts.
    """
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, list):
                return data
            else:
                return [data]
    except (json.JSONDecodeError, ValueError):
        out = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    out.append(obj)
                except json.JSONDecodeError:
                    continue
        return out


# ─── 3) MAIN BLEU COMPUTATION WITH DEBUG ─────────────────────────────────────────

if __name__ == "__main__":
    # 3A) Load gold_data (list of dicts)
    gold_data = load_gold(GOLD_VAL_JSON)
    if not isinstance(gold_data, list):
        raise ValueError(f"{GOLD_VAL_JSON} must load as a list of dicts.")

    print(f"Loaded {len(gold_data)} gold entries")
    
    # DEBUG: Show first few entries
    print("\n=== FIRST 3 GOLD ENTRIES ===")
    for i, entry in enumerate(gold_data[:3]):
        print(f"Entry {i}: {entry}")
        print(f"  Keys: {list(entry.keys()) if isinstance(entry, dict) else 'Not a dict'}")
        if isinstance(entry, dict):
            print(f"  img_name: {entry.get('img_name')} (type: {type(entry.get('img_name'))})")
            print(f"  doc_translation: {entry.get('doc_translation')} (type: {type(entry.get('doc_translation'))})")
        print()

    # Build gold_map: img_name → [ [ reference_token_list ] ]
    gold_map = {}
    skipped_gold = 0
    
    for entry in gold_data:
        if not isinstance(entry, dict):
            skipped_gold += 1
            continue
        img = entry.get("img_name")
        raw_ref_tokens = entry.get("doc_translation")
        
        # DEBUG: Check what we're getting
        if not isinstance(img, str):
            print(f"Skipping entry - img_name not string: {img} (type: {type(img)})")
            skipped_gold += 1
            continue
            
        if not isinstance(raw_ref_tokens, list):
            print(f"Skipping entry - doc_translation not list: {raw_ref_tokens} (type: {type(raw_ref_tokens)})")
            skipped_gold += 1
            continue

        # Join the raw list of Chinese tokens into one string
        ref_text = "".join(raw_ref_tokens)
        print(f"Reference text for {img}: '{ref_text}'")

        # Tokenize that joined string with jieba
        ref_tokens = list(jieba.cut(ref_text, cut_all=False))
        print(f"Reference tokens: {ref_tokens}")

        # Keep only if we got at least one token
        if len(ref_tokens) > 0:
            gold_map[img] = [ref_tokens]
        else:
            print(f"Skipping {img} - no reference tokens after jieba")
            skipped_gold += 1

    print(f"\nBuilt gold_map with {len(gold_map)} entries from {GOLD_VAL_JSON}")
    print(f"Skipped {skipped_gold} gold entries")

    # 3B) Load predicted dictionary { img_name → segmented Chinese string }
    with open(PREDICTED_VAL_JSON, "r", encoding="utf-8") as f:
        pred_dict = json.load(f)
    if not isinstance(pred_dict, dict):
        raise ValueError(f"{PREDICTED_VAL_JSON} must be a JSON dict mapping img_name → pred_text.")

    print(f"\nLoaded {len(pred_dict)} model translations from {PREDICTED_VAL_JSON}")
    
    # DEBUG: Show first few predictions
    print("\n=== FIRST 3 PREDICTIONS ===")
    for i, (img_name, pred_text) in enumerate(list(pred_dict.items())[:3]):
        print(f"Prediction {i}: {img_name} -> '{pred_text}' (type: {type(pred_text)})")

    # 3C) Align gold ↔️ pred and collect nonempty token lists
    all_references = []
    all_hypotheses = []
    skipped = 0
    debug_count = 0

    for img, hyp_str in pred_dict.items():
        debug_count += 1
        
        # Show debug info for first 5 examples
        if debug_count <= 5:
            print(f"\n--- Processing example {debug_count}: {img} ---")
            print(f"Hypothesis string: '{hyp_str}'")
        
        # 1) Must exist in gold
        if img not in gold_map:
            if debug_count <= 5:
                print(f"SKIPPED: {img} not in gold_map")
            skipped += 1
            continue

        # 2) Get gold reference tokens
        refs = gold_map[img]
        if debug_count <= 5:
            print(f"Gold references: {refs}")

        # 3) Hypothesis tokens - FIXED to use jieba
        hyp_tokens = list(jieba.cut(hyp_str, cut_all=False))
        if debug_count <= 5:
            print(f"Hypothesis tokens: {hyp_tokens}")
        
        if len(hyp_tokens) == 0:
            if debug_count <= 5:
                print(f"SKIPPED: No hypothesis tokens")
            skipped += 1
            continue

        if debug_count <= 5:
            print(f"KEPT: Adding to BLEU calculation")
            
        all_references.append(refs)
        all_hypotheses.append(hyp_tokens)

    print(f"\nScoring BLEU on {len(all_hypotheses)} examples (skipped {skipped})…")

    if len(all_hypotheses) == 0:
        print("No valid pairs to score. Exiting.")
        
        # Additional debugging
        print(f"\nDEBUG SUMMARY:")
        print(f"Gold entries loaded: {len(gold_data)}")
        print(f"Gold map built: {len(gold_map)}")
        print(f"Predictions loaded: {len(pred_dict)}")
        print(f"Examples skipped: {skipped}")
        
        # Check if there's any overlap in keys
        gold_keys = set(gold_map.keys())
        pred_keys = set(pred_dict.keys())
        overlap = gold_keys.intersection(pred_keys)
        print(f"Key overlap between gold and pred: {len(overlap)} out of {len(pred_keys)} predictions")
        
        if len(overlap) > 0:
            print(f"Sample overlapping keys: {list(overlap)[:5]}")
        else:
            print(f"Sample gold keys: {list(gold_keys)[:5]}")
            print(f"Sample pred keys: {list(pred_keys)[:5]}")
            
    else:
        # 3D) Compute BLEU with smoothing
        smoothie = SmoothingFunction().method4
        bleu_score = corpus_bleu(
            all_references,
            all_hypotheses,
            weights=(0.25, 0.25, 0.25, 0.25),
            smoothing_function=smoothie
        )
        print(f"\nValidation BLEU = {bleu_score * 100:.2f}\n")