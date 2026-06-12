import json
import torch
import jieba
import nltk
from transformers import MarianTokenizer, MarianMTModel
from sklearn.model_selection import train_test_split
from nltk.translate.bleu_score import corpus_bleu
from tqdm import tqdm

# ─── CONFIG ───

MODEL_DIR = "./finetuned_opus_en_zh"
DATA_JSON = "/home/vault/iwi5/iwi5294h/data_ocr/Dataset/jsons/train_dataset.json"
SEED = 42
TEST_SIZE = 0.1

# How many sentences to generate at once
BATCH_SIZE = 32

# ─── HELPER TO LOAD JSON OR JSONL ───

def load_json_or_jsonl(path):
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

# ─── LOAD MODEL & TOKENIZER ───

device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = MarianTokenizer.from_pretrained(MODEL_DIR)
model     = MarianMTModel.from_pretrained(MODEL_DIR).to(device)
model.eval()

# ─── LOAD & SPLIT DATA ───

raw = load_json_or_jsonl(DATA_JSON)

filtered = [
    e for e in raw
    if isinstance(e, dict)
    and "ordered_src_doc" in e
    and "doc_translation" in e
    and e["ordered_src_doc"]
    and e["doc_translation"]
]

_, val_examples = train_test_split(
    filtered, test_size=TEST_SIZE, random_state=SEED
)

print(f"# of validation examples = {len(val_examples)}")

# ─── PREPARE ALL SOURCE STRINGS & REFERENCES ───

all_src_texts = [" ".join(e["ordered_src_doc"]) for e in val_examples]
all_true_tgts = ["".join(e["doc_translation"]) for e in val_examples]

# ─── GENERATE IN BATCHES ───

all_references = []
all_hypotheses = []

num_batches = (len(all_src_texts) + BATCH_SIZE - 1) // BATCH_SIZE

for i in tqdm(range(num_batches), desc="Generating batches"):
    start = i * BATCH_SIZE
    end   = min((i + 1) * BATCH_SIZE, len(all_src_texts))
    batch_src = all_src_texts[start:end]
    batch_tgt = all_true_tgts[start:end]

    # Tokenize entire batch at once
    enc = tokenizer(
        batch_src,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=512
    ).to(device)

    # Generate translations for the whole batch
    with torch.no_grad():
        gen_ids = model.generate(
            **enc,
            max_length=512,
            num_beams=5,
            early_stopping=True
        )

    # Decode all predictions in this batch
    preds = [
        tokenizer.decode(g, skip_special_tokens=True)
        for g in gen_ids
    ]

    # Tokenize references & predictions (jieba) and append to lists
    for true_tgt, pred in zip(batch_tgt, preds):
        ref_tokens  = list(jieba.cut(true_tgt, cut_all=False))
        pred_tokens = list(jieba.cut(pred, cut_all=False))

        # NLTK expects references as a list of lists
        all_references.append([ref_tokens])
        all_hypotheses.append(pred_tokens)

# ─── COMPUTE BLEU ───

bleu_score = corpus_bleu(
    all_references,
    all_hypotheses,
    weights=(0.25, 0.25, 0.25, 0.25)  # BLEU-4
)

print(f"Validation NLTK BLEU = {bleu_score * 100:.2f}")
