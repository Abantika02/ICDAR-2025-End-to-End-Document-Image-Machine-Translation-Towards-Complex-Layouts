import os
import json
import time
import base64
import random
import re
from io import BytesIO
from typing import Dict, List, Any, Optional
import httpx
from PIL import Image
from tqdm import tqdm
from dotenv import load_dotenv

# ----------------------------
# CONFIG
# ----------------------------
ENV_PATH = "/home/hpc/iwi5/iwi5294h/Abantika/end_to_end_mistral/.env.save"
VALID_JSON = "/home/vault/iwi5/iwi5294h/data_ocr/Dataset/jsons/validset.json"
VALID_IMG_DIR = "/home/vault/iwi5/iwi5294h/data_ocr/Dataset/imgs/validset"
OUT_VALID_PRED = "/home/hpc/iwi5/iwi5294h/Abantika/end_to_end_mistral/preds/mistral_e2e_zeroshot_valid_zh.json"
TEST_JSON = "/home/vault/iwi5/iwi5294h/data_ocr/Dataset/jsons/testset_wo_label.json"
TEST_IMG_DIR = "/home/vault/iwi5/iwi5294h/data_ocr/Dataset/imgs/testset"
OUT_TEST_PRED = "/home/hpc/iwi5/iwi5294h/Abantika/end_to_end_mistral/preds/mistral_e2e_zeroshot_test_zh.json"
MODEL_NAME = "pixtral-12b-latest"
MISTRAL_CHAT_URL = "https://api.mistral.ai/v1/chat/completions"
# Generation
MAX_TOKENS = 2048
TEMPERATURE = 0.0

# Batch processing
BATCH_SIZE = None

# Rate limit - conservative for zero-shot
RETRY = 10
BASE_SLEEP = 30.0
SLEEP_BETWEEN_CALLS_SEC = 45.0
INITIAL_WAIT_SEC = 60.0

# Timeouts
CONNECT_TIMEOUT = 30.0
READ_TIMEOUT = 180.0
WRITE_TIMEOUT = 60.0

# Image compression - smaller = less tokens
MAX_SIDE = 768
JPEG_QUALITY = 70
FORCE_RGB = True

# ----------------------------
# API KEY MANAGER
# ----------------------------
class APIKeyManager:
    def __init__(self):
        load_dotenv(ENV_PATH)
        self.keys = []
        self.current_index = 0
        self.failed_keys = set()
        for i in range(1, 10):
            key = os.environ.get(f"MISTRAL_API_KEY_{i}")
            if key:
                self.keys.append(key)
        old_key = os.environ.get("MISTRAL_API_KEY")
        if old_key and old_key not in self.keys:
            self.keys.append(old_key)
        if not self.keys:
            raise RuntimeError("No API keys found")
        print(f"🔑 Loaded {len(self.keys)} API keys")
    def get_current_key(self) -> str:
        return self.keys[self.current_index]
    def get_key_number(self) -> int:
        return self.current_index + 1
    def rotate_key(self) -> bool:
        self.failed_keys.add(self.current_index)
        for _ in range(len(self.keys)):
            self.current_index = (self.current_index + 1) % len(self.keys)
            if self.current_index not in self.failed_keys:
                print(f"🔄 Switched to key #{self.get_key_number()}")
                return True
        return False
    def reset_failed_keys(self):
        self.failed_keys.clear()
    def has_available_keys(self) -> bool:
        return len(self.failed_keys) < len(self.keys)

key_manager: Optional[APIKeyManager] = None

# ----------------------------
# IO HELPERS
# ----------------------------
def load_ndjson(path: str) -> List[Dict[str, Any]]:
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out

def load_existing_preds(out_json: str) -> Dict[str, str]:
    if os.path.exists(out_json):
        try:
            with open(out_json, "r", encoding="utf-8") as f:
                return json.load(f)
        except:
            return {}
    return {}

def atomic_save_json(out_json: str, preds: Dict[str, str]) -> None:
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    tmp = out_json + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(preds, f, ensure_ascii=False, indent=2)
    os.replace(tmp, out_json)

# ----------------------------
# IMAGE PROCESSING
# ----------------------------
def image_to_small_jpeg_data_uri(path: str) -> str:
    img = Image.open(path)
    if FORCE_RGB:
        img = img.convert("RGB")
    w, h = img.size
    scale = min(MAX_SIDE / max(w, h), 1.0)
    if scale < 1.0:
        img = img.resize((int(w * scale), int(h * scale)), Image.BICUBIC)
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=JPEG_QUALITY, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64}"

# ----------------------------
# ZERO-SHOT PROMPT (NO EXAMPLE IMAGE!)
# ----------------------------
def build_zeroshot_messages(target_image_uri: str) -> List[Dict[str, Any]]:
    system_msg = (
        "You are an expert document OCR and translation assistant. "
        "Given a document image, extract all text in correct reading order "
        "and translate it to Simplified Chinese. "
        "Output ONLY the Chinese translation. No explanations, no markdown, no labels."
    )
    user_prompt = (
        "Extract all text from this document image and translate to Simplified Chinese.\n"
        "Rules:\n"
        "1. Read in correct order (top-to-bottom, left-to-right)\n"
        "2. Translate everything to Chinese\n"
        "3. Keep numbers as-is\n"
        "4. Output ONLY Chinese text, nothing else"
    )
    return [
        {"role": "system", "content": system_msg},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": target_image_uri}},
                {"type": "text", "text": user_prompt},
            ],
        }
    ]

# ----------------------------
# API CALL
# ----------------------------
def mistral_chat_complete(
    client: httpx.Client,
    api_key: str,
    messages: List[Dict[str, Any]],
) -> str:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
    }
    resp = client.post(MISTRAL_CHAT_URL, headers=headers, json=payload)
    if resp.status_code == 429:
        raise httpx.HTTPStatusError(
            message="429 Too Many Requests",
            request=resp.request,
            response=resp,
        )
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"].strip()

def mistral_zeroshot_with_rotation(
    http_client: httpx.Client,
    image_path: str,
) -> str:
    global key_manager
    target_uri = image_to_small_jpeg_data_uri(image_path)
    messages = build_zeroshot_messages(target_uri)
    while key_manager.has_available_keys():
        api_key = key_manager.get_current_key()
        for attempt in range(1, RETRY + 1):
            try:
                return mistral_chat_complete(http_client, api_key, messages)
            except httpx.HTTPStatusError as e:
                if "429" in str(e):
                    wait = min(BASE_SLEEP * attempt, 120.0) + random.uniform(0, 5)
                    print(f"⚠️ Key #{key_manager.get_key_number()} limited (attempt {attempt}/{RETRY}). Wait {wait:.0f}s...")
                    time.sleep(wait)
                    if attempt == RETRY:
                        if not key_manager.rotate_key():
                            raise RuntimeError("All keys exhausted")
                        break
                else:
                    raise
            except Exception as e:
                wait = BASE_SLEEP + random.uniform(0, 5)
                print(f"⚠️ Error: {e}. Wait {wait:.0f}s...")
                time.sleep(wait)
    raise RuntimeError("All keys exhausted")

# ----------------------------
# RUN SPLITS
# ----------------------------
def run_split(
    json_path: str,
    img_dir: str,
    out_json: str,
    batch_size: int = 50,
) -> bool:
    global key_manager
    data = load_ndjson(json_path)
    preds = load_existing_preds(out_json)
    done = {k for k, v in preds.items() if isinstance(v, str) and v.strip()}
    todo = [it for it in data if it.get("img_name") and it.get("img_name") not in done]
    batch = todo[:batch_size]
    print(f"   📊 Total: {len(data)}, Done: {len(done)}, Remaining: {len(todo)}, Batch: {len(batch)}")
    if not batch:
        print("   ✅ All done!")
        return True
    timeout = httpx.Timeout(connect=CONNECT_TIMEOUT, read=READ_TIMEOUT, write=WRITE_TIMEOUT, pool=READ_TIMEOUT)
    success = 0
    with httpx.Client(timeout=timeout) as client:
        pbar = tqdm(batch, desc=f"Zero-shot {os.path.basename(json_path)}")
        for item in pbar:
            img_name = item.get("img_name")
            img_path = os.path.join(img_dir, img_name)
            if not os.path.exists(img_path):
                preds[img_name] = ""
                atomic_save_json(out_json, preds)
                continue
            try:
                zh = mistral_zeroshot_with_rotation(client, img_path)
                preds[img_name] = zh
                success += 1
                pbar.set_postfix({"done": len(done) + success, "key": f"#{key_manager.get_key_number()}"})
            except RuntimeError as e:
                if "exhausted" in str(e).lower():
                    print(f"\n❌ {e}")
                    atomic_save_json(out_json, preds)
                    return False
                preds[img_name] = ""
            except Exception as e:
                print(f"❌ {img_name}: {e}")
                preds[img_name] = ""
            atomic_save_json(out_json, preds)
            time.sleep(SLEEP_BETWEEN_CALLS_SEC)
            # Reset keys every 15 images
            if success > 0 and success % 15 == 0:
                key_manager.reset_failed_keys()
    print(f"✅ Saved: {out_json} (total={len(preds)}, new={success})")
    return True

def main():
    global key_manager
    key_manager = APIKeyManager()
    print(f"\n⏳ Waiting {INITIAL_WAIT_SEC}s for rate limit reset...")
    time.sleep(INITIAL_WAIT_SEC)
    print("\n" + "=" * 50)
    print("🎯 ZERO-SHOT MODE (No few-shot image = less tokens!)")
    print(f"   Batch: {BATCH_SIZE} | Sleep: {SLEEP_BETWEEN_CALLS_SEC}s")
    print("=" * 50 + "\n")
    print("🚀 VALID set...")
    if not run_split(VALID_JSON, VALID_IMG_DIR, OUT_VALID_PRED, BATCH_SIZE):
        print("\n⚠️ Keys exhausted. Run again later.")
        return
    key_manager.reset_failed_keys()
    print("\n⏳ Pausing 60s...")
    time.sleep(60)
    print("\n🚀 TEST set...")
    if not run_split(TEST_JSON, TEST_IMG_DIR, OUT_TEST_PRED, BATCH_SIZE):
        print("\n⚠️ Keys exhausted. Run again later.")
        return
    print("\n✅ All done!")

if __name__ == "__main__":
    main()