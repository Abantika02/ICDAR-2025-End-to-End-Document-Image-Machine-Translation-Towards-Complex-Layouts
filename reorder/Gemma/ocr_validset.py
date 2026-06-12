# ocr_validset.py

import os
import base64
import json
import torch
from transformers import AutoProcessor, Gemma3ForConditionalGeneration

print("===== STARTING VALIDSET OCR PASS =====")

# Hugging Face token from environment.
# Run this before executing if needed:
# export HF_TOKEN="your_hf_token"
hf_token = os.environ.get("HF_TOKEN")

model_id = "google/gemma-3-12b-it"

model = Gemma3ForConditionalGeneration.from_pretrained(
    model_id,
    device_map="auto",
    token=hf_token
).eval()

processor = AutoProcessor.from_pretrained(
    model_id,
    token=hf_token
)

print("CUDA available:", torch.cuda.is_available())
print("Model device:", next(model.parameters()).device)


def image_file_to_base64(path: str) -> str:
    """
    Read an image from disk and return a 'data:<mime>;base64,...' string.
    Automatically maps old /home/vault paths to current /home/users/bose paths.
    """

    old_root = "/home/vault/iwi5/iwi5294h/data_ocr/Dataset/imgs"
    new_root = "/home/users/bose/COMPUTERVISION/Dataset/imgs"

    if not os.path.exists(path) and path.startswith(old_root):
        remapped_path = path.replace(old_root, new_root)
        if os.path.exists(remapped_path):
            path = remapped_path

    if not os.path.exists(path):
        raise FileNotFoundError(f"Image not found even after path remapping: {path}")

    ext = os.path.splitext(path)[1].lower()

    if ext in [".jpg", ".jpeg"]:
        mime_type = "image/jpeg"
    elif ext == ".png":
        mime_type = "image/png"
    else:
        mime_type = "application/octet-stream"

    with open(path, "rb") as image_file:
        encoded = base64.b64encode(image_file.read()).decode("utf-8")

    return f"data:{mime_type};base64,{encoded}"


# ----------------------------------------------------------------
# KEEP YOUR SAME 13 FEW-SHOT EXAMPLES HERE.
# You do NOT need to manually change their /home/vault/... paths.
# The image_file_to_base64() function above will remap them automatically.
# ----------------------------------------------------------------

messages = [
    {
        "role": "system",
        "content": [{
            "type": "text",
            "text": (
                "You are an OCR assistant. For every image provided, extract the text "
                "in the correct reading order as demonstrated in the examples. Follow the format exactly."
            )
        }]
    },

    # Paste your same few-shot Example #1 to Example #13 here exactly as before.
    # No path replacement is needed because image_file_to_base64() handles it.
]


# ----------------------------------------------------------------
# Current validation paths
# ----------------------------------------------------------------

test_images_dir = "/home/users/bose/COMPUTERVISION/Dataset/imgs/validset"
validset_json_path = "/home/users/bose/COMPUTERVISION/Dataset/jsons/validset.json"
output_json_path = "/home/users/bose/COMPUTERVISION/Abantika/reorder/Gemma/Output/extracted_texts_validset_REAL_VALID.json"

os.makedirs(os.path.dirname(output_json_path), exist_ok=True)

# IMPORTANT: use "w", not "a", to avoid mixing old/test outputs.
with open(validset_json_path, "r", encoding="utf-8") as fin, \
     open(output_json_path, "w", encoding="utf-8") as fout:

    for line_idx, line in enumerate(fin, start=1):
        try:
            data = json.loads(line)
        except json.JSONDecodeError:
            print(f"[WARN] Malformed JSON line {line_idx}; skipping.")
            continue

        img_name = data.get("img_name")

        if not img_name:
            print(f"[WARN] No img_name at line {line_idx}; skipping.")
            continue

        img_path = os.path.join(test_images_dir, img_name)

        if not os.path.exists(img_path):
            print(f"[WARN] Image not found: {img_path} -> skipping.")
            continue

        final_user_message = {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": image_file_to_base64(img_path)
                },
                {
                    "type": "text",
                    "text": "Please extract the ordered text from this image following the demonstrated format."
                }
            ]
        }

        conversation = messages + [final_user_message]

        inputs = processor.apply_chat_template(
            conversation,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt"
        ).to(model.device, dtype=torch.bfloat16)

        input_len = inputs["input_ids"].shape[-1]

        with torch.inference_mode():
            gen = model.generate(
                **inputs,
                max_new_tokens=500,
                do_sample=False
            )[0][input_len:]

        decoded = processor.decode(gen, skip_special_tokens=True).strip()

        json.dump({img_name: decoded}, fout, ensure_ascii=False)
        fout.write("\n")
        fout.flush()

        print(f"[{line_idx}] Done: {img_name}")

        del inputs, gen, decoded
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

print("===== FINISHED PROCESSING VALIDSET =====")
print(f"Output written to: {output_json_path}")