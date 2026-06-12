#!/usr/bin/env python3
"""
Pre-download DeepSeek-OCR-2 model to custom directory.
Run this once before running the main inference job.
"""

import os
import sys

# ============================================================

# SET CUSTOM MODEL CACHE DIRECTORY

# ============================================================

MODEL_CACHE_DIR = "/home/vault/iwi5/iwi5294h/models/deepseek-ocr2"

# Create directory

os.makedirs(MODEL_CACHE_DIR, exist_ok=True)

# Set environment variables BEFORE importing transformers

os.environ["HF_HOME"] = MODEL_CACHE_DIR
os.environ["TRANSFORMERS_CACHE"] = MODEL_CACHE_DIR
os.environ["HF_DATASETS_CACHE"] = MODEL_CACHE_DIR

print("=" * 60)
print("📥 DeepSeek-OCR-2 Model Download")
print(f"   Destination: {MODEL_CACHE_DIR}")
print("=" * 60)

# Now import transformers

try:
    from transformers import AutoModel, AutoTokenizer
    print("✅ Transformers imported successfully")
except ImportError as e:
    print(f"❌ Failed to import transformers: {e}")
    print("   Please install: pip install transformers==4.46.3")
    sys.exit(1)

MODEL_NAME = "deepseek-ai/DeepSeek-OCR-2"

# Download tokenizer

print("\n📥 Step 1/2: Downloading tokenizer...")
try:
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
        cache_dir=MODEL_CACHE_DIR,
    )
    print("   ✅ Tokenizer downloaded!")
except Exception as e:
    print(f"   ❌ Tokenizer download failed: {e}")
    sys.exit(1)

# Download model

print("\n📥 Step 2/2: Downloading model...")
print("   (This may take 10-30 minutes depending on internet speed)")
try:
    model = AutoModel.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
        use_safetensors=True,
        cache_dir=MODEL_CACHE_DIR,
    )
    print("   ✅ Model downloaded!")
except Exception as e:
    print(f"   ❌ Model download failed: {e}")
    sys.exit(1)

# Check size

print("\n📊 Calculating download size...")
total_size = 0
for root, dirs, files in os.walk(MODEL_CACHE_DIR):
    for f in files:
        filepath = os.path.join(root, f)
        if os.path.exists(filepath):
            total_size += os.path.getsize(filepath)

print(f"   Total size: {total_size / 1024**3:.2f} GB")
print(f"   Location: {MODEL_CACHE_DIR}")

print("\n" + "=" * 60)
print("✅ DOWNLOAD COMPLETE!")
print("   You can now run the inference script.")
print("=" * 60)