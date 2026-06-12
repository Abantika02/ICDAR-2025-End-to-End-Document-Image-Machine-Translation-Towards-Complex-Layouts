import json

VALIDSET = "/home/users/bose/COMPUTERVISION/Dataset/jsons/validset.json"
TESTSET = "/home/users/bose/COMPUTERVISION/Dataset/jsons/testset_wo_label.json"
GEMMA_REORDER = "/home/users/bose/COMPUTERVISION/Abantika/reorder/Gemma/Output/extracted_texts_validset.json"
GEMMA_TRANSLATED = "/home/users/bose/COMPUTERVISION/Abantika/translate/Output/Validation_Set/translated_reordered_Gemma_val.json"

def load_json_or_jsonl(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data
    except json.JSONDecodeError:
        out = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    out.append(json.loads(line))
        return out

def get_keys(path):
    data = load_json_or_jsonl(path)

    if isinstance(data, dict):
        return set(data.keys())

    keys = set()
    for item in data:
        if isinstance(item, dict):
            if "img_name" in item:
                keys.add(item["img_name"])
            else:
                keys.update(item.keys())
    return keys

val_keys = get_keys(VALIDSET)
test_keys = get_keys(TESTSET)
reorder_keys = get_keys(GEMMA_REORDER)
translated_keys = get_keys(GEMMA_TRANSLATED)

print("validset:", len(val_keys))
print("testset:", len(test_keys))
print("Gemma reorder:", len(reorder_keys))
print("Gemma translated:", len(translated_keys))

print("\nGemma reorder vs validset:", len(reorder_keys & val_keys))
print("Gemma reorder vs testset:", len(reorder_keys & test_keys))

print("\nGemma translated vs validset:", len(translated_keys & val_keys))
print("Gemma translated vs testset:", len(translated_keys & test_keys))

print("\nFirst 5 Gemma reorder keys:")
for k in list(reorder_keys)[:5]:
    print(k)

print("\nFirst 5 Gemma translated keys:")
for k in list(translated_keys)[:5]:
    print(k)