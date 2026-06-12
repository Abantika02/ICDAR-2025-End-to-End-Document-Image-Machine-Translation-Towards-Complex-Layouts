import os
import json
import torch
import numpy as np
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    Trainer,
    TrainingArguments,
    DataCollatorForSeq2Seq,
    # EarlyStoppingCallback,  ← removed, since no eval callbacks can run
)

########################################
# 1) CONFIGURATION
########################################

MODEL_PATH = (
    "/home/vault/iwi5/iwi5294h/models/opus-mt-en-zh/"
    "models--Helsinki-NLP--opus-mt-en-zh/"
    "snapshots/408d9bc410a388e1d9aef112a2daba955b945255"
)

DATA_JSON  = "/home/vault/iwi5/iwi5294h/data_ocr/Dataset/jsons/train_dataset.json"
OUTPUT_DIR = "./finetuned_opus_en_zh"

MAX_LENGTH = 512
BATCH_SIZE = 8
NUM_EPOCHS = 75       # Fixed; no early stopping in this version
LEARNING_RATE = 2e-5
WARMUP_STEPS = 500
SAVE_STEPS = 1000
SEED = 42

########################################
# 2) DATASET CLASS
########################################

class EnZhDataset(Dataset):
    """
    Expects a list of dicts, each with keys:
      - "ordered_src_doc" : List[str]   (English tokens)
      - "doc_translation" : List[str]   (Chinese tokens/characters)
    Joins English tokens with spaces and Chinese tokens without spaces.
    """
    def __init__(self, examples, tokenizer, max_length=512):
        self.examples = examples
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        item = self.examples[idx]

        src_text = " ".join(item.get("ordered_src_doc", []))
        tgt_text = "".join(item.get("doc_translation", []))

        model_inputs = self.tokenizer(
            src_text,
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        with self.tokenizer.as_target_tokenizer():
            labels = self.tokenizer(
                tgt_text,
                max_length=self.max_length,
                truncation=True,
                padding="max_length",
                return_tensors="pt",
            )

        input_ids = model_inputs["input_ids"].squeeze()
        attention_mask = model_inputs["attention_mask"].squeeze()

        label_ids = labels["input_ids"].squeeze()
        label_ids[label_ids == self.tokenizer.pad_token_id] = -100

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": label_ids,
        }

########################################
# 3) LOAD & PREPARE DATA (handles JSON or JSONL)
########################################

def load_json_or_jsonl(json_path):
    """
    Try to load as a single JSON array; if that fails (Extra data),
    fall back to line-by-line JSONL or concatenated JSON objects.
    """
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, list):
                return data
            return [data]
    except (json.JSONDecodeError, ValueError):
        examples = []
        with open(json_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    examples.append(obj)
                except json.JSONDecodeError:
                    buffer = line
                    while True:
                        next_part = f.readline()
                        if not next_part:
                            break
                        buffer += next_part
                        try:
                            obj = json.loads(buffer)
                            examples.append(obj)
                            break
                        except json.JSONDecodeError:
                            continue
        return examples

def load_and_split(json_path, test_size=0.1, seed=SEED):
    raw = load_json_or_jsonl(json_path)
    filtered = [
        e for e in raw
        if (
            isinstance(e, dict)
            and "ordered_src_doc" in e
            and "doc_translation" in e
            and e["ordered_src_doc"]
            and e["doc_translation"]
        )
    ]
    train_examples, val_examples = train_test_split(
        filtered, test_size=test_size, random_state=seed
    )
    return train_examples, val_examples

########################################
# 4) MAIN FINETUNING LOGIC
########################################

def main():
    # a) set random seed
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    # b) load tokenizer & model from local snapshot
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_PATH)

    # c) load + split data
    train_data, val_data = load_and_split(DATA_JSON, test_size=0.1, seed=SEED)
    print(f"  → #Train examples = {len(train_data)}")
    print(f"  → #Validation examples = {len(val_data)}")

    # d) create Datasets
    train_dataset = EnZhDataset(train_data, tokenizer, max_length=MAX_LENGTH)
    val_dataset   = EnZhDataset(val_data,   tokenizer, max_length=MAX_LENGTH)

    # e) data collator (pads dynamically, shifts labels)
    data_collator = DataCollatorForSeq2Seq(
        tokenizer          = tokenizer,
        model              = model,
        padding            = True,
        label_pad_token_id = -100,
    )

    # f) training arguments (no eval-on-the-fly, no early stopping)
    training_args = TrainingArguments(
        output_dir                   = OUTPUT_DIR,
        overwrite_output_dir         = True,
        num_train_epochs             = NUM_EPOCHS,
        per_device_train_batch_size  = BATCH_SIZE,
        per_device_eval_batch_size   = BATCH_SIZE,
        learning_rate                = LEARNING_RATE,
        warmup_steps                 = WARMUP_STEPS,
        weight_decay                 = 0.01,
        logging_dir                  = os.path.join(OUTPUT_DIR, "logs"),
        logging_steps                = 100,

        # ─── Remove all unsupported eval arguments ───
        # We only save checkpoints every SAVE_STEPS; no on-the-fly validation.
        save_steps                   = SAVE_STEPS,
        save_total_limit             = 3,

        fp16                         = True,
        gradient_accumulation_steps  = 2,
        dataloader_pin_memory        = False,
        seed                         = SEED,
    )

    # g) define Trainer (no EarlyStoppingCallback)
    trainer = Trainer(
        model         = model,
        args          = training_args,
        train_dataset = train_dataset,
        eval_dataset  = val_dataset,  # will not be used unless manually evaluated
        tokenizer     = tokenizer,
        data_collator = data_collator,
    )

    # h) train! (no early stopping—runs full NUM_EPOCHS)
    trainer.train()

    # i) save final checkpoint + tokenizer
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    # j) if you want a final evaluation on val_data, do it manually:
    print("Running final evaluation on validation set…")
    metrics = trainer.evaluate(eval_dataset=val_dataset)
    print(metrics)

if __name__ == "__main__":
    main()
