# An Analysis of Lightweight Models for Document Image Machine Translation

Research code for the paper **"An Analysis of Lightweight Models for Document Image Machine Translation"**, submitted to **ICDAR 2026**.

**Authors:** Abantika Bose, Thomas Gorges, Lukas Hüttner, Linda-Sophie Schneider, Mathias Seuret, Fei Wu, and Vincent Christlein  
**Affiliation:** Pattern Recognition Lab, Friedrich-Alexander-Universität Erlangen-Nürnberg, Germany  
**Contact:** abantika.bose@fau.de

This project studies **Document Image Machine Translation (DIMT)** for an **ICDAR 2026 submission**, using the ICDAR 2025 DIMT Track 1 benchmark. The goal is to translate English document images into Chinese while preserving the logical reading order of the original document. This is difficult for multi-column pages, web documents, tables, figures, sidebars, and noisy OCR outputs.

The central research question is whether lightweight, modular systems can compete with much larger multimodal models. The experiments compare compact reading-order recovery pipelines, large-model few-shot systems, and direct end-to-end multimodal translation.

## Project Overview

The repository contains code and outputs for three DIMT paradigms:

1. **Lightweight modular pipelines**
   - Recover English reading order from document images or OCR tokens.
   - Translate reordered English text into Chinese using fine-tuned MarianMT.

2. **Large-model and multimodal comparators**
   - Pixtral, Gemma-3, Mistral OCR, and DeepSeek-OCR-2 based systems.
   - Used either directly for image-to-Chinese translation or as OCR/reading-order components before MarianMT.

3. **Evaluation and analysis**
   - BLEU computation for English reading-order recovery.
   - Chinese translation BLEU with Jieba segmentation.
   - Bootstrap confidence intervals for selected systems.
   - BLEU scatter plot generation.

## Repository Structure

```text
.
├── README.md
├── environment.yml
├── requirements.txt
├── bleu_score_plot.py
├── bleu_score_scatter.png
├── bleu_score_scatter.svg
├── results/
│   ├── validation_scores.csv          # Final validation BLEU summary
│   ├── validation_scores_with_ci.csv  # Validation BLEU with reported CIs
│   ├── bleu_score_scatter.png
│   └── bleu_score_scatter.svg
├── reorder/
│   ├── LayoutLM_V3_T5/        # LayoutLMv3 + T5-Small training and inference
│   ├── TrOCR/                 # TrOCR reading-order baseline
│   ├── Mistral_OCR/           # Mistral OCR reading-order extraction
│   ├── Pixtral/               # Pixtral few-shot and fine-tuning experiments
│   ├── Llama4/                # LLaMA-4 based reading-order inference
│   ├── Gemma/                 # Gemma-3 reading-order inference
│   ├── bleuscore.py           # English reading-order BLEU evaluation
│   └── job.sh                 # SLURM launcher for reordering experiments
├── translate/
│   ├── translate_finetune.py          # MarianMT fine-tuning
│   ├── translate_reordered.py         # Translate reordered English predictions
│   ├── translate_reordered_Gemma.py   # Gemma-specific translation pipeline
│   ├── compute_bleu*.py               # Translation BLEU and CI scripts
│   ├── finetuned_opus_en_zh/          # Fine-tuned MarianMT checkpoint
│   ├── Output/                        # Translation outputs
│   └── logs/                          # SLURM logs
├── end_to_end_mistral/
│   ├── mistral_zeroshot.py
│   ├── mistral_end_to_end_image2zh.py
│   ├── mistral_multikey*.py
│   ├── preds/                         # Mistral/Pixtral prediction JSON files
│   └── logs/
└── end_to_end_deepseekocrv2/
    ├── deepseekocrv2_inference.py     # DeepSeek-OCR-2 two-pass pipeline
    ├── model_download.py
    ├── bleu_score*.py
    ├── preds/                         # DeepSeek OCR and translation predictions
    └── logs/
```

## Method Summary

### Stage 1: Reading-Order Recovery

The project evaluates several ways to convert a document image or OCR output into correctly ordered English text:

- **TrOCR baseline:** page-level image-to-text generation fine-tuned for reading-order text output.
- **Mistral OCR + rule reflow:** inference-only OCR with geometric ordering.
- **LayoutLMv3 + T5-Small (LM3-T5):** layout-aware OCR token and bounding-box encoding with T5-Small sequence generation.
- **Gemma-3, Pixtral, and LLaMA-4:** large multimodal/few-shot reading-order systems.
- **DeepSeek-OCR-2:** OCR-oriented multimodal model used both directly and as a hybrid OCR/reading-order component.

### Stage 2: English-to-Chinese Translation

Reordered English text is translated with **Helsinki-NLP/opus-mt-en-zh**, fine-tuned on ICDAR DIMT training pairs:

- Source: `ordered_src_doc`
- Target: `doc_translation`
- Maximum sequence length: 512
- Beam search: 5 beams
- Chinese post-processing: Jieba segmentation before BLEU evaluation

## Dataset

Experiments use the **ICDAR 2025 DIMT Track 1** benchmark:

- 300,000 training document images
- 1,000 validation images
- 1,000 test images
- English document images with OCR words, bounding boxes, ground-truth reading order, and Chinese translations

The dataset is not included in this repository. Many scripts currently contain absolute HPC paths from the original experiment environment, so update path constants before running locally or on another cluster.

## Installation

Create the Conda environment:

```bash
conda env create -f environment.yml
conda activate ocr_env
```

Or install the Python dependencies directly:

```bash
pip install -r requirements.txt
```

Core dependencies include:

- PyTorch
- Hugging Face Transformers
- Datasets
- Accelerate
- SentencePiece
- NLTK
- Jieba
- SacreBLEU
- Pillow
- Mistral AI client
- ijson

## Running the Pipelines

Most experiments were run through SLURM scripts on an HPC cluster. Before running, edit dataset paths, model cache paths, output paths, and API key locations in the relevant scripts.

### Train LayoutLMv3 + T5-Small

```bash
python reorder/LayoutLM_V3_T5/T5_LayoutLM_V3_with_tensorboard.py
```

### Fine-tune MarianMT

```bash
python translate/translate_finetune.py
```

SLURM launcher:

```bash
sbatch translate/job_finetune.sh
```

### Translate Reordered English Predictions

```bash
python translate/translate_reordered.py
```

SLURM launcher:

```bash
sbatch translate/job_translate.sh
```

### Run DeepSeek-OCR-2 End-to-End / Hybrid Pipeline

```bash
python end_to_end_deepseekocrv2/deepseekocrv2_inference.py
```

SLURM launcher:

```bash
sbatch end_to_end_deepseekocrv2/job_deepseekocrv2_inference.sh
```

### Compute BLEU Scores

English reading-order BLEU:

```bash
python reorder/bleuscore.py
```

Chinese translation BLEU:

```bash
python translate/compute_bleu.py
```

Translation BLEU with bootstrap confidence interval:

```bash
python translate/compute_bleu_with_ci.py
```

## Validation Results

All reported scores are computed on the ICDAR DIMT validation set because official test annotations were not publicly available during the study.

### Modular Pipeline Results

Translation BLEU confidence intervals are 95% bootstrap CIs where reported in the paper.

| Reordering model | Parameters | Setup | Reorder BLEU | Translation BLEU | 95% CI |
| --- | ---: | --- | ---: | ---: | ---: |
| TrOCR baseline | 333M | Fine-tuned, 20 epochs | 0.3054 | 0.1946 | - |
| Mistral OCR + rule reflow | <1B | Inference only | 0.4832 | 0.2393 | - |
| LM3-T5-V1 | 186M | Fine-tuned, 30 epochs | 0.6060 | 0.2766 | - |
| LM3-T5-V2 | 186M | Fine-tuned, 100 epochs | **0.8092** | **0.3627** | **[0.3519, 0.3731]** |
| Gemma-3 | 12.2B | 13-shot prompting | 0.7178 | 0.3225 | [0.3113, 0.3334] |

### Direct Multimodal Translation

| System | Parameters | Setting | Stages | Translation BLEU |
| --- | ---: | --- | ---: | ---: |
| Pixtral | 12.7B | Zero-shot direct image-to-Chinese | 1 | 0.2928 |
| DeepSeek-OCR-2 | 3B | Two-pass prompted direct multimodal | 2 | 0.0275 |
| LM3-T5-V2 -> MarianMT | 264M | Fine-tuned modular baseline | 2 | **0.3627** |

### Hybrid and Diagnostic Multimodal Results

| Pipeline | Passes | English BLEU | Translation BLEU | 95% CI |
| --- | ---: | ---: | ---: | ---: |
| Pixtral few-shot -> MarianMT | 2 | 0.5536 | 0.2894 | - |
| Pixtral fine-tuned, 100 epochs -> MarianMT | 2 | 0.6336 | 0.3037 | [0.2903, 0.3173] |
| DeepSeek-OCR-2 two-pass prompted | 2 | 0.6429 | 0.0275 | - |
| DeepSeek-OCR-2 prompted -> MarianMT | 2 | 0.6429 | 0.3023 | [0.2890, 0.3152] |

## Key Findings

- Reading-order recovery is the main bottleneck for DIMT; translation BLEU closely follows English reading-order BLEU.
- The compact **LM3-T5-V2 -> MarianMT** pipeline achieves the best validation translation BLEU, despite using far fewer parameters than large multimodal models.
- Direct multimodal translation can be simpler, but it is less reliable for this benchmark.
- DeepSeek-OCR-2 produces useful ordered English text, but direct Chinese translation is weak; pairing it with MarianMT greatly improves performance.
- Lightweight modular systems are strong candidates for lower-cost, privacy-sensitive, or resource-constrained document translation deployments.

## Citation

If you use this repository, please cite the paper once the official ICDAR 2026 proceedings entry is available.

```bibtex
@inproceedings{bose2026lightweightdimt,
  title     = {An Analysis of Lightweight Models for Document Image Machine Translation},
  author    = {Bose, Abantika and Gorges, Thomas and H{\"u}ttner, Lukas and Schneider, Linda-Sophie and Seuret, Mathias and Wu, Fei and Christlein, Vincent},
  booktitle = {Submitted to ICDAR 2026},
  year      = {2026}
}
```

## Notes

- The repository contains experiment scripts, generated predictions, logs, plots, and a fine-tuned MarianMT checkpoint.
- Some scripts use absolute paths from the FAU/NHR HPC environment and should be parameterized before reuse.
- API-based experiments require valid provider credentials and should not commit `.env` files or API keys.
