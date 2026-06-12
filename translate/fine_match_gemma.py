import json
import glob
import os

pred_path = "/home/users/bose/COMPUTERVISION/Abantika/translate/Output/Validation_Set/translated_reordered_Gemma_val.json"

search_roots = [
    "/home/users/bose/COMPUTERVISION/Dataset/jsons",
    "/home/users/bose/COMPUTERVISION",
    "/home/vault/iwi5/iwi5294h/data_ocr/Dataset/jsons",
]

def load_json_or_jsonl(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, list):
                return data
            if isinstance(data, dict):
                return [data]
    except Exception:
        objs = []
        try:
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        objs.append(json.loads(line))
            return objs
        except Exception:
            return []

with open(pred_path, "r", encoding="utf-8") as f:
    pred = json.load(f)

pred_keys = set(pred.keys())

for root in search_roots:
    for path in glob.glob(os.path.join(root, "**", "*.json"), recursive=True):
        data = load_json_or_jsonl(path)
        gold_keys = set()

        for x in data:
            if isinstance(x, dict) and "img_name" in x:
                gold_keys.add(x["img_name"])

        if not gold_keys:
            continue

        overlap = len(pred_keys & gold_keys)

        if overlap > 0:
            print(f"FOUND overlap={overlap}: {path}")