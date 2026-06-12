#!/usr/bin/env python3
"""
DeepSeek-OCR-2: Submission-ready Two-Pass Pipeline (ROBUST v2)

Phase 1 (robust): Image -> OCR reading order -> PLAIN English paragraph
  - Try prompt A (plain text, strongly worded)
  - If output contains grounding tags / HTML tables / is too short:
      retry with prompt B (grounded markdown) and CORRECTLY strip tags to plain paragraph

Phase 2 (robust): English -> Simplified Chinese
  - Translate only the cleaned plain English
  - Chunking + retries if output is empty/weak

Outputs:
  OUT_VALID_EN, OUT_TEST_EN: img_name -> plain English
  OUT_VALID_ZH, OUT_TEST_ZH: img_name -> Chinese translation

KEY FIXES vs v1:
  - normalize_to_plain_paragraph() now correctly extracts text FROM grounded output
    instead of accidentally deleting it
  - HTML tables are flattened to readable text (cell values preserved)
  - Markdown heading markers stripped cleanly
  - Stronger plain-text OCR prompt with explicit numbered rules
"""

import os
import json
import gc
import re
import glob
import shutil
import torch
from typing import Dict, List, Tuple
from tqdm import tqdm

# ============================================================
# CACHE (before transformers import)
# ============================================================

MODEL_CACHE_DIR = "/home/vault/iwi5/iwi5294h/models/deepseek-ocr2"
os.makedirs(MODEL_CACHE_DIR, exist_ok=True)
os.environ["HF_HOME"] = MODEL_CACHE_DIR
os.environ["HF_DATASETS_CACHE"] = MODEL_CACHE_DIR

from transformers import AutoModel, AutoTokenizer

# ============================================================
# PATHS / CONFIG
# ============================================================

MODEL_NAME = "deepseek-ai/DeepSeek-OCR-2"

VALID_JSON    = "/home/vault/iwi5/iwi5294h/data_ocr/Dataset/jsons/validset.json"
VALID_IMG_DIR = "/home/vault/iwi5/iwi5294h/data_ocr/Dataset/imgs/validset"

TEST_JSON    = "/home/vault/iwi5/iwi5294h/data_ocr/Dataset/jsons/testset_wo_label.json"
TEST_IMG_DIR = "/home/vault/iwi5/iwi5294h/data_ocr/Dataset/imgs/testset"

OUT_VALID_EN = "/home/hpc/iwi5/iwi5294h/Abantika/end_to_end_deepseekocrv2/preds/deepseek_ocr2_valid_en_v2.json"
OUT_TEST_EN  = "/home/hpc/iwi5/iwi5294h/Abantika/end_to_end_deepseekocrv2/preds/deepseek_ocr2_test_en_v2.json"

OUT_VALID_ZH = "/home/hpc/iwi5/iwi5294h/Abantika/end_to_end_deepseekocrv2/preds/deepseek_ocr2_valid_zh_v2.json"
OUT_TEST_ZH  = "/home/hpc/iwi5/iwi5294h/Abantika/end_to_end_deepseekocrv2/preds/deepseek_ocr2_test_zh_v2.json"

TEMP_OUTPUT_DIR = "/home/hpc/iwi5/iwi5294h/Abantika/end_to_end_deepseekocrv2/temp_ocr_output"
os.makedirs(TEMP_OUTPUT_DIR, exist_ok=True)

# DeepSeek OCR infer settings
BASE_SIZE  = 1024
IMAGE_SIZE = 768
CROP_MODE  = True

# Submission robustness thresholds
MIN_EN_CHARS = 80    # if OCR result too short, treat as bad
MIN_ZH_CHARS = 10   # if zh has too few Chinese chars, treat as weak

# Translation chunking
CHUNK_CHARS_PRIMARY = 1600
CHUNK_CHARS_RETRY   = 800

# ============================================================
# PROMPTS
# ============================================================

# Phase-1 prompt A: strongly worded plain text (v2)
OCR_PROMPT_PLAIN = (
    "<image>\n"
    "You are an OCR assistant. Your only job is to transcribe the text in this image.\n"
    "Rules (strictly follow ALL of them):\n"
    "1. Output ONLY the transcribed text. Nothing else.\n"
    "2. Do NOT output bounding boxes, coordinates, or JSON.\n"
    "3. Do NOT output <|ref|>, <|det|>, <|grounding|>, or any special tags.\n"
    "4. Do NOT output HTML or markdown tables.\n"
    "5. Preserve reading order (top-to-bottom, left-to-right).\n"
    "6. Separate sections with a single space. Output as one continuous paragraph.\n"
    "Begin transcription now:"
)

# Phase-1 prompt B: grounded markdown fallback
# (model outputs tags, but we now strip them correctly)
OCR_PROMPT_GROUNDED = "<image>\n<|grounding|>Convert the document to structured text."

# Phase-2 translation prompt (strict)
TRANSLATE_PROMPT_STRICT = """请将下面的英文翻译成简体中文。

规则：
1) 保留所有数字、ID、日期、单位、代码不变
2) 不要添加解释或注释
3) 不要输出英文原文
4) 只输出中文译文（必须是中文）

英文：
{text}

中文：
"""

# Even stricter retry prompt
TRANSLATE_PROMPT_RETRY = """请把下面英文逐句翻译成简体中文。

硬性规则：
- 必须输出中文；禁止输出英文
- 数字、ID、日期、单位、代码保持不变
- 不要解释；不要加标题；不要加"翻译："

英文：
{text}

中文：
"""

# ============================================================
# UTILS
# ============================================================

def clear_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_ndjson(path: str) -> List[Dict]:
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def load_json(path: str) -> Dict[str, str]:
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def save_json(path: str, data: Dict[str, str]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def clean_temp_dir():
    if os.path.exists(TEMP_OUTPUT_DIR):
        for f in glob.glob(os.path.join(TEMP_OUTPUT_DIR, "*")):
            try:
                if os.path.isfile(f):
                    os.remove(f)
                elif os.path.isdir(f):
                    shutil.rmtree(f)
            except Exception:
                pass


def _extract_text_from_infer_result(result) -> str:
    if result is None:
        return ""
    if isinstance(result, str):
        return result
    if isinstance(result, dict):
        for k in ["text", "content", "result", "md", "markdown", "output"]:
            v = result.get(k, "")
            if isinstance(v, str) and v.strip():
                return v
        return ""
    if isinstance(result, list):
        try:
            return "\n".join([str(x) for x in result if x])
        except Exception:
            return ""
    return ""


def _read_saved_outputs_from_temp() -> str:
    """Read any files saved by model.infer() to TEMP_OUTPUT_DIR."""
    # Prefer .txt then .md then anything
    for pattern in ["**/*.txt", "**/*.md", "**/*"]:
        files = glob.glob(os.path.join(TEMP_OUTPUT_DIR, pattern), recursive=True)
        for fp in files:
            if os.path.isfile(fp):
                try:
                    with open(fp, "r", encoding="utf-8") as f:
                        c = f.read().strip()
                    if c and len(c) > 10:
                        return c
                except Exception:
                    pass
    return ""


def count_zh_chars(s: str) -> int:
    return len(re.findall(r"[\u4e00-\u9fff]", s or ""))


def split_into_chunks(text: str, max_chars: int) -> List[str]:
    text = (text or "").strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    parts = re.split(r"(?<=[.!?])\s+", text)
    chunks, cur = [], ""
    for p in parts:
        if not p:
            continue
        if len(cur) + len(p) + 1 <= max_chars:
            cur = (cur + " " + p).strip()
        else:
            if cur.strip():
                chunks.append(cur.strip())
            cur = p.strip()
    if cur.strip():
        chunks.append(cur.strip())
    return chunks


# ============================================================
# TEXT NORMALIZATION  (FIXED v2)
# ============================================================

# Tightly matched patterns — only eat the metadata, never bleed into content
_REF_BLOCK_RE = re.compile(r"<\|ref\|>[^<]*<\|/ref\|>")
_DET_BLOCK_RE = re.compile(r"<\|det\|>\[\[.*?\]\]<\|/det\|>")
_STRAY_TAG_RE = re.compile(r"<\|[^|]*\|>")          # <|grounding|> etc.
_SHORT_HTML_RE = re.compile(r"<[^>]{0,80}>")         # residual HTML tags


def _flatten_html_tables(s: str) -> str:
    """
    Replace <table>...</table> blocks with flat space-separated cell text.

    Example:
      <table><tr><td>Name</td><td>Score</td></tr><tr><td>Alice</td><td>95</td></tr></table>
      -> "Name Score Alice 95"

    This preserves all cell values in reading order before we strip the tags.
    """
    def _replace_table(m: re.Match) -> str:
        inner = m.group(0)
        cells = re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", inner,
                           flags=re.IGNORECASE | re.DOTALL)
        return " ".join(c.strip() for c in cells if c.strip())

    return re.sub(r"<table[\s\S]*?</table>", _replace_table, s,
                  flags=re.IGNORECASE)


def normalize_to_plain_paragraph(s: str) -> str:
    """
    Convert ANY DeepSeek-OCR-2 output to a clean plain-text paragraph.

    Correctly handles three output styles:
      A) Already plain text          -> clean whitespace only
      B) Grounded markdown with tags -> strip metadata blocks, keep content lines
      C) HTML tables mixed in        -> extract cell text in reading order

    Key insight about grounded format:
      <|ref|>label<|/ref|><|det|>[[x1,y1,x2,y2]]<|/det|>   <- METADATA LINE
      Actual OCR text lives here on the next line(s)          <- CONTENT

    We strip only the metadata tag pairs, leaving the content untouched.
    """
    if not s:
        return ""

    # Step 1: Flatten HTML tables BEFORE stripping tags (preserves cell text)
    s = _flatten_html_tables(s)

    # Step 2: Strip grounding metadata tag pairs
    #   <|ref|>label<|/ref|>  and  <|det|>[[x,y,x,y]]<|/det|>
    s = _REF_BLOCK_RE.sub("", s)
    s = _DET_BLOCK_RE.sub("", s)

    # Step 3: Remove any remaining stray special tags e.g. <|grounding|>
    s = _STRAY_TAG_RE.sub(" ", s)

    # Step 4: Remove residual short HTML tags (after table flattening)
    s = _SHORT_HTML_RE.sub(" ", s)

    # Step 5: Strip markdown heading markers  ## Title -> Title
    s = re.sub(r"^\s*#{1,6}\s+", "", s, flags=re.MULTILINE)

    # Step 6: Join hyphenated line-breaks  (e.g. "infor-\nmation" -> "information")
    s = re.sub(r"-\n\s*", "", s)

    # Step 7: Collapse all whitespace/newlines to single spaces
    s = re.sub(r"\s*\n\s*", " ", s)
    s = re.sub(r"\s{2,}", " ", s)
    s = s.strip()

    return s


def contains_grounding_markup(s: str) -> bool:
    """Return True if raw model output has grounding tags that need cleaning."""
    if not s:
        return False
    return bool(
        re.search(r"<\|ref\|>", s) or
        re.search(r"<\|det\|>", s) or
        re.search(r"<table", s, re.IGNORECASE)
    )


# ============================================================
# MODEL
# ============================================================

def load_model():
    print("\n" + "=" * 60)
    print("Loading DeepSeek-OCR-2 (AutoModel + infer)")
    print("=" * 60)

    clear_memory()
    if not torch.cuda.is_available():
        raise RuntimeError("No GPU found!")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
        cache_dir=MODEL_CACHE_DIR
    )

    try:
        model = AutoModel.from_pretrained(
            MODEL_NAME,
            trust_remote_code=True,
            use_safetensors=True,
            cache_dir=MODEL_CACHE_DIR,
            _attn_implementation="flash_attention_2"
        )
        print("✅ Flash Attention 2 enabled")
    except Exception as e:
        print(f"⚠️  Flash Attention failed ({e}), using default attention")
        model = AutoModel.from_pretrained(
            MODEL_NAME,
            trust_remote_code=True,
            use_safetensors=True,
            cache_dir=MODEL_CACHE_DIR
        )

    model = model.eval().cuda().to(torch.bfloat16)

    if not hasattr(model, "infer") or not callable(getattr(model, "infer")):
        raise RuntimeError("Model does not expose infer().")

    return model, tokenizer


# ============================================================
# INFERENCE HELPER
# ============================================================

def infer_once(model, tokenizer, prompt: str, image_path: str,
               save_results: bool) -> str:
    """
    Run model.infer() once, return raw string output.
    Cleans temp dir before and after to avoid stale file reads.
    """
    clean_temp_dir()
    os.makedirs(TEMP_OUTPUT_DIR, exist_ok=True)

    try:
        result = model.infer(
            tokenizer,
            prompt=prompt,
            image_file=image_path,
            output_path=TEMP_OUTPUT_DIR,
            base_size=BASE_SIZE,
            image_size=IMAGE_SIZE,
            crop_mode=CROP_MODE,
            save_results=save_results,
            eval_mode=True
        )
    except Exception:
        clean_temp_dir()
        return ""

    text = _extract_text_from_infer_result(result).strip()

    # Fallback: read any files the model saved to disk
    if not text and save_results:
        text = _read_saved_outputs_from_temp()

    clean_temp_dir()
    return (text or "").strip()


# ============================================================
# PHASE 1: OCR  (FIXED v2)
# ============================================================

def phase1_plain_robust(model, tokenizer, image_path: str) -> str:
    """
    Extract text from image as a clean plain-text paragraph.

    Strategy:
      1. Try strongly-worded plain-text prompt (prompt A)
         -> if clean and long enough: done
      2. Fallback: grounded markdown prompt (prompt B)
         -> normalize_to_plain_paragraph() now handles this correctly
      3. If both too short: try prompt A again without save_results
         (sometimes helps with certain model/driver combos)

    Returns a plain paragraph string.
    """
    # ── Attempt 1: plain prompt ──
    raw_a = infer_once(model, tokenizer, OCR_PROMPT_PLAIN, image_path,
                       save_results=True)
    plain_a = normalize_to_plain_paragraph(raw_a)

    if plain_a and len(plain_a) >= MIN_EN_CHARS and not contains_grounding_markup(raw_a):
        return plain_a

    # ── Attempt 2: grounded prompt, strip correctly ──
    raw_b = infer_once(model, tokenizer, OCR_PROMPT_GROUNDED, image_path,
                       save_results=True)
    plain_b = normalize_to_plain_paragraph(raw_b)

    # Pick whichever produced more content so far
    best = plain_b if len(plain_b) >= len(plain_a) else plain_a

    # ── Attempt 3: if still weak, retry plain prompt without save_results ──
    if len(best) < MIN_EN_CHARS:
        raw_c = infer_once(model, tokenizer, OCR_PROMPT_PLAIN, image_path,
                           save_results=False)
        plain_c = normalize_to_plain_paragraph(raw_c)
        if len(plain_c) > len(best):
            best = plain_c

    return best


# ============================================================
# PHASE 2: TRANSLATION  (unchanged logic, cleaner input now)
# ============================================================

def translate_chunk(model, tokenizer, image_path: str,
                    chunk: str, retry: bool) -> str:
    prompt_body = (TRANSLATE_PROMPT_RETRY if retry else TRANSLATE_PROMPT_STRICT).format(
        text=chunk
    )
    prompt = "<image>\n" + prompt_body
    out = infer_once(model, tokenizer, prompt, image_path, save_results=False)
    # Strip any "中文：" prefix the model might echo
    out = re.sub(r"^\s*中文[:：]\s*", "", out).strip()
    return out


def phase2_translate_robust(model, tokenizer, image_path: str,
                             english_plain: str) -> str:
    """
    Translate plain English -> Simplified Chinese with retries.

    Flow:
      - Split into primary chunks (up to CHUNK_CHARS_PRIMARY chars each)
      - For each chunk: translate with strict prompt
      - If Chinese char count is too low: re-split into smaller chunks
        and retry with even stricter prompt
      - Join all chunk outputs
    """
    if not english_plain.strip():
        return ""

    chunks = split_into_chunks(english_plain, CHUNK_CHARS_PRIMARY)
    outputs: List[str] = []

    for ch in chunks:
        zh = translate_chunk(model, tokenizer, image_path, ch, retry=False)

        # Weak or empty? retry with smaller chunks + stricter prompt
        if count_zh_chars(zh) < MIN_ZH_CHARS:
            sub_chunks = split_into_chunks(ch, CHUNK_CHARS_RETRY)
            sub_outs = []
            for sub in sub_chunks:
                zh2 = translate_chunk(model, tokenizer, image_path, sub, retry=True)
                sub_outs.append(zh2.strip())
            zh = " ".join(x for x in sub_outs if x).strip()

        outputs.append(zh.strip())

    return " ".join(o for o in outputs if o).strip()


# ============================================================
# TWO-PASS PIPELINE
# ============================================================

def run_two_pass(model, tokenizer, image_path: str) -> Tuple[str, str]:
    """Run Phase 1 (OCR) then Phase 2 (translate). Returns (english, chinese)."""
    en = phase1_plain_robust(model, tokenizer, image_path)
    zh = phase2_translate_robust(model, tokenizer, image_path, en) if en else ""
    return en, zh


# ============================================================
# SPLIT PROCESSING
# ============================================================

def process_split(model, tokenizer, json_path: str, img_dir: str,
                  out_en: str, out_zh: str):
    data     = load_ndjson(json_path)
    preds_en = load_json(out_en)
    preds_zh = load_json(out_zh)

    # Skip images already successfully translated
    done = {k for k, v in preds_zh.items() if isinstance(v, str) and v.strip()}
    todo = [it for it in data if it.get("img_name") and it["img_name"] not in done]

    split_name = os.path.basename(json_path).replace(".json", "").upper()
    print("\n" + "=" * 60)
    print(f"{split_name}: total={len(data)}  done={len(done)}  remaining={len(todo)}")
    print("=" * 60)

    if not os.path.exists(img_dir):
        print(f"❌ Image directory not found: {img_dir}")
        return
    if not todo:
        print("✅ Already complete — nothing to do")
        return

    ok = ocr_empty = zh_weak = errors = ooms = 0
    clear_memory()

    pbar = tqdm(todo, desc=split_name)
    for idx, item in enumerate(pbar):
        img_name = item["img_name"]
        img_path = os.path.join(img_dir, img_name)

        if not os.path.exists(img_path):
            print(f"\n⚠️  Missing image: {img_path}")
            preds_en[img_name] = ""
            preds_zh[img_name] = ""
            save_json(out_en, preds_en)
            save_json(out_zh, preds_zh)
            continue

        try:
            en, zh = run_two_pass(model, tokenizer, img_path)
            preds_en[img_name] = en
            preds_zh[img_name] = zh

            if not en.strip():
                ocr_empty += 1
            elif count_zh_chars(zh) < MIN_ZH_CHARS:
                zh_weak += 1
                if zh_weak <= 5:
                    print(f"\n⚠️  Weak ZH for {img_name} | "
                          f"en_len={len(en)} zh_chars={count_zh_chars(zh)}")
                    print(f"    EN preview: {en[:120]}")
            else:
                ok += 1

            pbar.set_postfix({
                "ok": ok,
                "ocr_empty": ocr_empty,
                "zh_weak": zh_weak,
                "err": errors,
                "oom": ooms,
            })

        except torch.cuda.OutOfMemoryError:
            ooms += 1
            clear_memory()
            print(f"\n💥 OOM on {img_name}")
            preds_en[img_name] = ""
            preds_zh[img_name] = ""

        except Exception as e:
            errors += 1
            if errors <= 5:
                print(f"\n❌ Error on {img_name}: {e}")
            preds_en[img_name] = ""
            preds_zh[img_name] = ""

        # Save after every image (crash-safe)
        save_json(out_en, preds_en)
        save_json(out_zh, preds_zh)

        # Periodic memory cleanup
        if (idx + 1) % 15 == 0:
            clear_memory()

    print("\n" + "=" * 60)
    print(f"DONE — ok={ok}  ocr_empty={ocr_empty}  zh_weak={zh_weak}  "
          f"errors={errors}  ooms={ooms}")
    print("=" * 60)


# ============================================================
# MAIN
# ============================================================

def main():
    print("\n" + "=" * 60)
    print("DeepSeek-OCR-2  |  Robust End-to-End Pipeline v2")
    print("Phase 1: Image -> Plain English paragraph")
    print("Phase 2: English -> Simplified Chinese")
    print("=" * 60)

    os.makedirs(os.path.dirname(OUT_VALID_EN), exist_ok=True)

    model, tokenizer = load_model()

    # ── Sanity test on first VALID image ──
    print("\n[Sanity check on first VALID image...]")
    try:
        any_img = None
        if os.path.exists(VALID_IMG_DIR):
            for fn in sorted(os.listdir(VALID_IMG_DIR)):
                fp = os.path.join(VALID_IMG_DIR, fn)
                if os.path.isfile(fp):
                    any_img = fp
                    break
        if any_img:
            print(f"  Image: {any_img}")
            en, zh = run_two_pass(model, tokenizer, any_img)
            print(f"  EN ({len(en)} chars): {en[:300]}")
            print(f"  ZH ({count_zh_chars(zh)} zh-chars): {zh[:200]}")
        else:
            print("  No images found for sanity check")
    except Exception as e:
        print(f"  Sanity check failed: {e}")

    # ── Process splits ──
    print("\n" + "=" * 60)
    print("Processing VALID split...")
    process_split(model, tokenizer,
                  VALID_JSON, VALID_IMG_DIR,
                  OUT_VALID_EN, OUT_VALID_ZH)

    clear_memory()

    print("\n" + "=" * 60)
    print("Processing TEST split...")
    process_split(model, tokenizer,
                  TEST_JSON, TEST_IMG_DIR,
                  OUT_TEST_EN, OUT_TEST_ZH)

    print("\n✅ ALL COMPLETE")
    print(f"  EN outputs: {OUT_VALID_EN}")
    print(f"             {OUT_TEST_EN}")
    print(f"  ZH outputs: {OUT_VALID_ZH}")
    print(f"             {OUT_TEST_ZH}")


if __name__ == "__main__":
    main()