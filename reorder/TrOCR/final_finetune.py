import sys
sys.setrecursionlimit(10000)  # Increase recursion limit to avoid RecursionError

import os
import random
import torch
import ijson
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from dataclasses import dataclass

from transformers import (
    TrOCRProcessor,
    VisionEncoderDecoderModel,
    Trainer,
    TrainingArguments,
    TrainerCallback
)

import numpy as np
#import evaluate  # for BLEU (sacrebleu)


##############################################################################
# 1) CHUNKED READING OF NDJSON
##############################################################################
def wrap_json_lines(file):
    """
    Generator that wraps NDJSON lines into a JSON array.
    Yields an opening bracket, then each JSON line (with commas in between),
    and finally a closing bracket.
    """
    yield '['
    first = True
    for line in file:
        line = line.strip()
        if not line:
            continue
        if not first:
            yield ','
        first = False
        yield line
    yield ']'


class IteratorReader:
    """
    A file-like wrapper for an iterator that yields strings so ijson can parse them.
    """
    def __init__(self, iterator):
        self.iterator = iterator
        self.buffer = ''

    def read(self, size=-1):
        if size < 0:
            return ''.join(list(self.iterator))
        while len(self.buffer) < size:
            try:
                self.buffer += next(self.iterator)
            except StopIteration:
                break
        result = self.buffer[:size]
        self.buffer = self.buffer[size:]
        return result


def iter_ndjson_in_chunks(json_path, chunk_size=1000):
    """
    A generator that streams a large NDJSON file and yields chunks
    (lists of dicts) up to `chunk_size`.
    """
    with open(json_path, 'r', encoding='utf-8') as f:
        wrapped_iter = wrap_json_lines(f)
        reader = IteratorReader(wrapped_iter)
        objects = ijson.items(reader, 'item')
        chunk = []
        for obj in objects:
            chunk.append(obj)
            if len(chunk) == chunk_size:
                yield chunk
                chunk = []
        # yield any remaining items
        if chunk:
            yield chunk


##############################################################################
# 2) DATASET
##############################################################################
class OcrReorderDataset(Dataset):
    """
    Each data item must have:
      - "img_name": str
      - "ordered_src_doc": list of words
    """
    def __init__(self, data_list, image_dir, processor):
        self.data_list = data_list
        self.image_dir = image_dir
        self.processor = processor

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        item = self.data_list[idx]
        text_label = " ".join(item["ordered_src_doc"])

        # Load image
        image_path = os.path.join(self.image_dir, item["img_name"])
        image = Image.open(image_path).convert("RGB")

        # 1) Encode the image
        encoded_image = self.processor(images=image, return_tensors="pt")
        pixel_values = encoded_image["pixel_values"][0]  # shape: [3, H, W]

        # 2) Encode text as labels
        with self.processor.as_target_processor():
            encoded_text = self.processor(
                text_label,
                max_length=512,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
        labels = encoded_text["input_ids"][0]  # shape: [seq_len]

        return {
            "pixel_values": pixel_values,
            "labels": labels
        }


##############################################################################
# 3) CUSTOM COLLATOR
##############################################################################
@dataclass
class CustomCollator:
    """
    We manually stack 'pixel_values' and pad 'labels' to avoid
    needing 'input_ids' from a text-based seq2seq collator.
    """
    def __call__(self, features):
        # Stack all pixel_values
        pixel_values = [torch.tensor(f["pixel_values"], dtype=torch.float) for f in features]
        pixel_values = torch.stack(pixel_values, dim=0)  # [batch_size, 3, H, W]

        # Pad labels
        labels = [torch.tensor(f["labels"], dtype=torch.long) for f in features]
        labels = torch.nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=-100)

        return {
            "pixel_values": pixel_values,
            "labels": labels
        }


##############################################################################
# 4) BLEU EVALUATION WITH CUSTOM GENERATION
##############################################################################
# bleu = evaluate.load("sacrebleu")

# def run_generation_eval(model, processor, dataset, batch_size=4, device="cuda"):
#     """
#     Manually run generation on the entire `dataset`, decode,
#     and compute BLEU. This replaces `trainer.evaluate(predict_with_generate=True)`
#     in older transformers versions.
#     """
#     model.eval()
#     model.to(device)

#     dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=CustomCollator())
    
#     all_preds = []
#     all_labels = []

#     for batch in dataloader:
#         pixel_values = batch["pixel_values"].to(device)
#         # We won't feed 'labels' to generate(); just decode them ourselves
#         label_ids = batch["labels"].tolist()

#         # Generate predictions
#         with torch.no_grad():
#             generated_ids = model.generate(pixel_values)  # default generation

#         # Decode predictions
#         pred_texts = processor.batch_decode(generated_ids, skip_special_tokens=True)

#         # Decode references (mask -100 with the pad_token_id)
#         new_label_ids = []
#         for seq in label_ids:
#             new_seq = [token if token != -100 else processor.tokenizer.pad_token_id for token in seq]
#             new_label_ids.append(new_seq)
#         label_texts = processor.batch_decode(new_label_ids, skip_special_tokens=True)

#         all_preds.extend(pred_texts)
#         all_labels.extend(label_texts)

#     # Compute BLEU
#     references = [[ref] for ref in all_labels]
#     result = bleu.compute(predictions=all_preds, references=references)
#     return result["score"]


##############################################################################
# 5) LOGGING CALLBACK
##############################################################################
class PrintMetricsCallback(TrainerCallback):
    def on_train_end(self, args, state, control, **kwargs):
        # Called after trainer.train() completes for each chunk
        if state.log_history:
            last_log = state.log_history[-1]
            train_loss = last_log.get("loss", None)
            if train_loss is not None:
                print(f"Chunk done - Training Loss: {train_loss:.4f}")


##############################################################################
# 6) MAIN
##############################################################################
if __name__ == "__main__":
    print("Starting chunked training...")

    # A) Input paths
    train_json = "/home/vault/iwi5/iwi5294h/data_ocr/Dataset/jsons/train_dataset.json"
    #valid_json = "/home/vault/iwi5/iwi5294h/data_ocr/Dataset/jsons/validset.json"
    train_img_dir = "/home/vault/iwi5/iwi5294h/data_ocr/Dataset/imgs/output_train_img"
    #valid_img_dir = "/home/vault/iwi5/iwi5294h/data_ocr/Dataset/imgs/validset"

    local_save_path = "/home/woody/iwi5/iwi5294h/trocr_raw1"

    # B) Load model + processor
    global processor
    processor = TrOCRProcessor.from_pretrained(local_save_path, use_fast=True)
    model = VisionEncoderDecoderModel.from_pretrained(local_save_path)

    # Ensure the model config has a valid pad_token_id
    if model.config.pad_token_id is None:
        model.config.pad_token_id = processor.tokenizer.pad_token_id

    # Also ensure decoder_start_token_id
    if model.config.decoder_start_token_id is None:
        model.config.decoder_start_token_id = processor.tokenizer.bos_token_id

    # C) Validation data
    # def load_ndjson_as_list(json_path):
    #     data_list = []
    #     with open(json_path, 'r', encoding='utf-8') as f:
    #         wrapped_iter = wrap_json_lines(f)
    #         reader = IteratorReader(wrapped_iter)
    #         objects = ijson.items(reader, 'item')
    #         for obj in objects:
    #             data_list.append(obj)
    #     return data_list

    # print("Loading validation data in memory...")
    # valid_data_list = load_ndjson_as_list(valid_json)
    # valid_data_list = valid_data_list[0:100]  # just take a subset for quick testing
    # valid_dataset = OcrReorderDataset(valid_data_list, valid_img_dir, processor)
    # print(f"Validation set size: {len(valid_data_list)}")

    # D) TrainingArguments (no `predict_with_generate`)
    training_args = TrainingArguments(
        output_dir="/home/hpc/iwi5/iwi5294h/Abantika/TrOCR/trocr_fine_tuned_final",
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        learning_rate=1e-4,
        num_train_epochs=1,
        fp16=False,
        eval_strategy="no",   # We'll do manual evaluation
        save_strategy="no",         # We'll do manual model saving
        logging_strategy="steps",
        logging_steps=50
    )

    # E) Custom Collator
    data_collator = CustomCollator()

    # F) Trainer for training only (no compute_metrics, no predict_with_generate)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=None,  # set chunk by chunk
        eval_dataset=None,   # set to None because we do manual evaluation
        data_collator=data_collator,
        tokenizer=processor.feature_extractor,  # avoid warnings; older param name
    )
    trainer.add_callback(PrintMetricsCallback())

    # G) Chunked training loop with 25% data, and manual generation-based evaluation
    NUM_EPOCHS = 50
    best_bleu = -1.0
    best_model_path = "/home/woody/iwi5/iwi5294h/fune_tuned_trocr"
    max_samples = 6000  # Train on 25% (approx)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    for epoch in range(1, NUM_EPOCHS + 1):
        print(f"\n===== STARTING EPOCH {epoch}/{NUM_EPOCHS} =====")

        processed_samples = 0
        chunk_size = 6000
        chunk_index = 0

        # Stream the train set in chunks
        for chunk_data in iter_ndjson_in_chunks(train_json, chunk_size=chunk_size):
            if processed_samples >= max_samples:
                break

            # If this chunk would exceed max_samples, trim it
            if processed_samples + len(chunk_data) > max_samples:
                remaining = max_samples - processed_samples
                chunk_data = chunk_data[:remaining]

            processed_samples += len(chunk_data)
            chunk_index += 1
            print(f"  --> Loading chunk {chunk_index} with {len(chunk_data)} samples "
                  f"(Processed: {processed_samples}/{max_samples})")

            # Build dataset from this chunk
            chunk_dataset = OcrReorderDataset(chunk_data, train_img_dir, processor)
            trainer.train_dataset = chunk_dataset

            # Train for 1 pass over the chunk
            trainer.train()

            # Release memory after training this chunk
            del chunk_dataset
            del chunk_data
            torch.cuda.empty_cache()

        trainer.save_model(best_model_path)    

        # # MANUAL EVALUATION AFTER EPOCH
        # print("Starting manual validation (generation).......")
        # torch.cuda.empty_cache()
        # current_bleu = run_generation_eval(model, processor, valid_dataset, batch_size=4, device=device)
        # print(f"Epoch {epoch} done, BLEU = {current_bleu:.2f}")
        # print("Validation done.......")

        # # Track best BLEU and save model if improved
        # if current_bleu > best_bleu:
        #     best_bleu = current_bleu
        #     print(f"New best BLEU: {best_bleu:.2f}. Saving model.")
        #     trainer.save_model(best_model_path)

    # print(f"\nAll epochs done! Best BLEU was {best_bleu:.2f}")
    print(f"Best model saved to: {best_model_path}")
