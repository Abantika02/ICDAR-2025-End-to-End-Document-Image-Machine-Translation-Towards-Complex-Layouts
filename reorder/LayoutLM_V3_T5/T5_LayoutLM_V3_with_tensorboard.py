import sys
sys.setrecursionlimit(10000)  # Increase recursion limit to avoid RecursionError

import os
import math
import torch
import ijson
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter  # Added for TensorBoard
from dataclasses import dataclass
from tqdm import tqdm
from transformers import (
    AutoProcessor,
    LayoutLMv3Model,
    T5ForConditionalGeneration,
    AutoTokenizer,
    get_linear_schedule_with_warmup
)
from torch.optim import AdamW
from torch.nn import LayerNorm, GELU
import torch.nn.utils as nn_utils

##############################################################################
# 1) CHUNKED READING OF NDJSON
##############################################################################
def wrap_json_lines(file):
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
        if chunk:
            yield chunk

##############################################################################
# 2) DATASET CLASS (for LayoutLMv3 + T5)
##############################################################################
class OcrReorderDataset(Dataset):
    def __init__(self, data_list, image_dir, processor):
        self.data_list = data_list
        self.image_dir = image_dir
        self.processor = processor

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        item = self.data_list[idx]
        image_path = os.path.join(self.image_dir, item["img_name"])
        image = Image.open(image_path).convert("RGB")
        words = item["src_word_list"]
        boxes = item["src_wordbox_list"]
        target = " ".join(item.get("ordered_src_doc", words))
        return {"image": image, "words": words, "boxes": boxes, "target": target}

##############################################################################
# 3) CUSTOM COLLATOR (for LayoutLMv3 + T5)
##############################################################################

t5_tokenizer = AutoTokenizer.from_pretrained("t5-small")

@dataclass
class CustomCollator:
    processor: AutoProcessor

    def __call__(self, features):
        images = [f["image"] for f in features]
        words  = [f["words"] for f in features]
        boxes  = [f["boxes"] for f in features]
        targets= [f["target"] for f in features]

        encoding = self.processor(
            images,
            words,
            boxes=boxes,
            return_tensors="pt",
            padding=True,
            truncation=True
        )
        labels = t5_tokenizer(
            targets,
            return_tensors="pt",
            padding=True,
            truncation=True
        ).input_ids

        return {
            "pixel_values": encoding["pixel_values"],
            "input_ids": encoding["input_ids"],
            "attention_mask": encoding["attention_mask"],
            "bbox": encoding["bbox"],
            "labels": labels
        }

##############################################################################
# 4) MAIN TRAINING LOOP WITH IMPROVEMENTS AND FIXED EMBEDDING SLICING
##############################################################################
def main():
    # Paths
    train_json    = "/home/hpc/iwfa/iwfa110h/Uddipan/ocr/Data/Data/train_dataset.json"
    train_img_dir = "/home/hpc/iwfa/iwfa110h/Uddipan/ocr/Data/Data/output_train_img"
    save_dir      = "/home/vault/iwfa/iwfa110h/LAYOUT_LMV3_T5_SMALL"
    log_dir       = os.path.join(save_dir, "logs")  # Directory for TensorBoard logs
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    
    # Initialize TensorBoard writer
    writer = SummaryWriter(log_dir=log_dir)

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Models & Processor
    processor    = AutoProcessor.from_pretrained("microsoft/layoutlmv3-base", apply_ocr=False)
    layout_model = LayoutLMv3Model.from_pretrained("microsoft/layoutlmv3-base").to(device)
    t5_model     = T5ForConditionalGeneration.from_pretrained("t5-small").to(device)
    # Richer projection: Linear → LayerNorm → GELU
    projection = torch.nn.Sequential(
        torch.nn.Linear(768, t5_model.config.d_model),
        LayerNorm(t5_model.config.d_model),
        GELU()
    ).to(device)

    # Optimizer with weight decay
    optimizer = AdamW(
        list(layout_model.parameters()) +
        list(t5_model.parameters()) +
        list(projection.parameters()),
        lr=3e-5,
        weight_decay=0.01
    )

    # Training parameters
    NUM_EPOCHS  = 100
    max_samples = 6000
    chunk_size  = 1000
    batch_size  = 8

    # Scheduler: 10% warmup over total steps
    steps_per_ep = math.ceil(max_samples / batch_size)
    total_steps  = steps_per_ep * NUM_EPOCHS
    warmup_steps = int(0.1 * total_steps)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )

    # Mixed precision scaler
    scaler = torch.cuda.amp.GradScaler()

    data_collator = CustomCollator(processor)
    global_step   = 0

    for epoch in range(1, NUM_EPOCHS + 1):
        print(f"\n===== STARTING EPOCH {epoch}/{NUM_EPOCHS} =====")
        processed = 0
        chunk_idx = 0
        epoch_loss = 0.0
        epoch_samples = 0

        for chunk in iter_ndjson_in_chunks(train_json, chunk_size=chunk_size):
            if processed >= max_samples:
                break
            if processed + len(chunk) > max_samples:
                chunk = chunk[: (max_samples - processed)]
            processed += len(chunk)
            chunk_idx += 1
            print(f"  --> Chunk {chunk_idx}: {len(chunk)} samples (Total {processed}/{max_samples})")

            dataset = OcrReorderDataset(chunk, train_img_dir, processor)
            loader  = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=True,
                collate_fn=data_collator
            )

            layout_model.train(); t5_model.train(); projection.train()
            total_loss = 0
            chunk_samples = 0
            bar = tqdm(loader, desc=f"Epoch {epoch} Chunk {chunk_idx}")

            for batch in bar:
                optimizer.zero_grad()
                pv        = batch["pixel_values"].to(device)
                input_ids = batch["input_ids"].to(device)
                mask      = batch["attention_mask"].to(device)
                bbox      = batch["bbox"].to(device)
                labels    = batch["labels"].to(device)

                with torch.cuda.amp.autocast():
                    # LayoutLMv3 forward
                    layout_out = layout_model(
                        pixel_values=pv,
                        input_ids=input_ids,
                        attention_mask=mask,
                        bbox=bbox
                    )
                    # Keep only text token embeddings (no visual patches)
                    seq_len = input_ids.size(1)
                    text_feats = layout_out.last_hidden_state[:, :seq_len, :]
                    # Project to T5 embedding dimension
                    proj_feats = projection(text_feats)
                    # T5 forward using these embeddings
                    outputs = t5_model(
                        inputs_embeds=proj_feats,
                        attention_mask=mask,
                        labels=labels
                    )
                    loss = outputs.loss

                # Backward with gradient scaling
                scaler.scale(loss).backward()
                # Unscale and clip gradients
                scaler.unscale_(optimizer)
                nn_utils.clip_grad_norm_(
                    list(layout_model.parameters()) +
                    list(t5_model.parameters()) +
                    list(projection.parameters()),
                    max_norm=1.0
                )
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()

                # Update metrics
                batch_loss = loss.item()
                total_loss += batch_loss
                epoch_loss += batch_loss * len(batch["input_ids"])
                epoch_samples += len(batch["input_ids"])
                chunk_samples += len(batch["input_ids"])
                global_step += 1
                
                # Log batch metrics to TensorBoard
                writer.add_scalar('Loss/train_batch', batch_loss, global_step)
                writer.add_scalar('LearningRate', scheduler.get_last_lr()[0], global_step)
                
                bar.set_postfix(loss=batch_loss, lr=scheduler.get_last_lr()[0])

            # Log chunk metrics
            avg_chunk_loss = total_loss / len(loader)
            writer.add_scalar('Loss/train_chunk', avg_chunk_loss, global_step)
            print(f"Chunk {chunk_idx} done - Avg Loss: {avg_chunk_loss:.4f}")

            del dataset, loader
            torch.cuda.empty_cache()

        # Log epoch metrics
        avg_epoch_loss = epoch_loss / epoch_samples
        writer.add_scalar('Loss/train_epoch', avg_epoch_loss, epoch)
        writer.add_scalar('Loss/train_epoch_avg', avg_epoch_loss, epoch)
        print(f"Epoch {epoch} complete - Avg Loss: {avg_epoch_loss:.4f}")

        # Save every 5 epochs
        if epoch % 5 == 0:
            ckpt_path = os.path.join(save_dir, f"model_epoch_{epoch}.pth")
            proc_path = os.path.join(save_dir, f"processor_epoch_{epoch}")
            print(f"Saving checkpoint for epoch {epoch}")
            torch.save({
                'layout_model': layout_model.state_dict(),
                't5_model':     t5_model.state_dict(),
                'projection':   projection.state_dict(),
                'optimizer':    optimizer.state_dict(),
                'scheduler':    scheduler.state_dict(),
                'scaler':       scaler.state_dict(),
                'global_step':  global_step,
                'epoch':       epoch,
                'avg_loss':    avg_epoch_loss
            }, ckpt_path)
            processor.save_pretrained(proc_path)
            
            # Save TensorBoard logs
            writer.flush()

    # Close TensorBoard writer
    writer.close()
    print("\nTraining complete. Models saved every 5 epochs.")

if __name__ == "__main__":
    main()