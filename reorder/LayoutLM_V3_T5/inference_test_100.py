import os
import json
import torch
import ijson
from PIL import Image
from dataclasses import dataclass
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoProcessor,
    LayoutLMv3Model,
    T5ForConditionalGeneration,
    AutoTokenizer
)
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
            return ''.join(self.iterator)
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
# 2) INFERENCE DATASET & COLLATOR
##############################################################################
class OcrInferenceDataset(Dataset):
    def __init__(self, data_list, image_dir):
        self.data_list = data_list
        self.image_dir = image_dir

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        item     = self.data_list[idx]
        img_name = item["img_name"]
        img_path = os.path.join(self.image_dir, img_name)
        image    = Image.open(img_path).convert("RGB")
        words    = item["src_word_list"]
        boxes    = item["src_wordbox_list"]
        return {
            "image":    image,
            "words":    words,
            "boxes":    boxes,
            "img_name": img_name
        }

t5_tokenizer = AutoTokenizer.from_pretrained("t5-small")

@dataclass
class InferenceCollator:
    processor: AutoProcessor

    def __call__(self, features):
        images    = [f["image"] for f in features]
        words     = [f["words"] for f in features]
        boxes     = [f["boxes"] for f in features]
        img_names = [f["img_name"] for f in features]

        encoding = self.processor(
            images,
            words,
            boxes=boxes,
            return_tensors="pt",
            padding=True,
            truncation=True
        )

        return {
            "pixel_values":  encoding["pixel_values"],
            "input_ids":     encoding["input_ids"],
            "attention_mask":encoding["attention_mask"],
            "bbox":          encoding["bbox"],
            "img_names":     img_names
        }

##############################################################################
# 3) INFERENCE LOOP
##############################################################################
def run_inference(
    test_json: str,
    test_img_dir: str,
    output_json: str,
    checkpoint_dir: str,
    epoch: int = 30,
    device: torch.device = None,
    batch_size: int = 8,
    chunk_size: int = 500,
    max_output_length: int = 512
):
    # Device setup
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Paths for model and processor
    model_ckpt = os.path.join(checkpoint_dir, f"model_epoch_{epoch}.pth")
    proc_ckpt  = os.path.join(checkpoint_dir, f"processor_epoch_{epoch}")

    # Load processor
    processor = AutoProcessor.from_pretrained(proc_ckpt, apply_ocr=False)

    # Instantiate model architectures
    layout_model = LayoutLMv3Model.from_pretrained("microsoft/layoutlmv3-base")
    t5_model     = T5ForConditionalGeneration.from_pretrained("t5-small")

    # Build projection (must match training)
    projection = torch.nn.Sequential(
        torch.nn.Linear(768, t5_model.config.d_model),
        LayerNorm(t5_model.config.d_model),
        GELU()
    )

    # Load checkpoint state dicts
    ckpt = torch.load(model_ckpt, map_location="cpu")
    layout_model.load_state_dict(ckpt['layout_model'])
    t5_model.load_state_dict(ckpt['t5_model'])
    projection.load_state_dict(ckpt['projection'])

    # Move models to device and set eval mode
    layout_model.to(device).eval()
    t5_model.to(device).eval()
    projection.to(device).eval()

    # Prepare output JSON writer (streaming)
    writer = open(output_json, "w", encoding="utf-8")
    writer.write("{\n")
    first_entry = True

    # Iterate test data in chunks
    for chunk in iter_ndjson_in_chunks(test_json, chunk_size=chunk_size):
        ds     = OcrInferenceDataset(chunk, test_img_dir)
        loader = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=InferenceCollator(processor)
        )

        for batch in loader:
            pv        = batch["pixel_values"].to(device)
            mask      = batch["attention_mask"].to(device)
            bbox      = batch["bbox"].to(device)
            img_names = batch["img_names"]
            input_ids = batch["input_ids"].to(device)

            with torch.no_grad(), torch.cuda.amp.autocast():
                lm_out     = layout_model(
                    pixel_values=pv,
                    input_ids=input_ids,
                    attention_mask=mask,
                    bbox=bbox
                )
                seq_len    = input_ids.size(1)
                text_feats = lm_out.last_hidden_state[:, :seq_len, :]
                proj_feats = projection(text_feats)

                gen_ids = t5_model.generate(
                    inputs_embeds=proj_feats,
                    attention_mask=mask,
                    max_length=max_output_length
                )

            texts = t5_tokenizer.batch_decode(gen_ids, skip_special_tokens=True)

            # Stream-write results
            for img_name, txt in zip(img_names, texts):
                if not first_entry:
                    writer.write(",\n")
                first_entry = False
                writer.write(f"{json.dumps(img_name)}: {json.dumps(txt, ensure_ascii=False)}")

            writer.flush()

            # Free up GPU memory
            del pv, mask, bbox, lm_out, text_feats, proj_feats, gen_ids, input_ids
            torch.cuda.empty_cache()

        del ds, loader
        torch.cuda.empty_cache()

    writer.write("\n}")
    writer.close()
    print(f"Inference complete — results written to {output_json}")

##############################################################################
# ENTRY POINT
##############################################################################
if __name__ == "__main__":
    run_inference(
        test_json   = "/home/vault/iwi5/iwi5294h/data_ocr/Dataset/jsons/testset_wo_label.json",
        test_img_dir= "/home/vault/iwi5/iwi5294h/data_ocr/Dataset/imgs/testset",
        output_json = "/home/hpc/iwi5/iwi5294h/Abantika/reorder/LayoutLM_V3_T5/Output/predictions_test_100.json",
        checkpoint_dir = "/home/woody/iwi5/iwi5294h/LAYOUT_LMV3_T5_SMALL",
        epoch       = 100,
        batch_size  = 8,
        chunk_size  = 1000,
        max_output_length = 512
    )
