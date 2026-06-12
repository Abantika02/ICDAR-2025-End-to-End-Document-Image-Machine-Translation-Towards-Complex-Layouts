#!/bin/bash -l
#SBATCH --account=iwi5
#SBATCH --gres=gpu:v100:1
#SBATCH --partition=v100
#SBATCH --time=2:00:00
#SBATCH --export=NONE
#SBATCH --job-name=download_deepseek
#SBATCH --output=/home/hpc/iwi5/iwi5294h/Abantika/end_to_end_deepseekocrv2/logs/download_model.out
#SBATCH --error=/home/hpc/iwi5/iwi5294h/Abantika/end_to_end_deepseekocrv2/logs/download_model.err

# ===============================

# Environment Configuration

# ===============================

export HTTP_PROXY=http://proxy:80
export HTTPS_PROXY=http://proxy:80

unset SLURM_EXPORT_ENV

# Load modules

module load python/3.12-conda

# Activate your environment

conda activate /home/woody/iwi5/iwi5294h/software/private/conda/envs/ocr_env

# Set model cache directory

export HF_HOME=/home/vault/iwi5/iwi5294h/models/deepseek-ocr2
export TRANSFORMERS_CACHE=/home/vault/iwi5/iwi5294h/models/deepseek-ocr2
export HF_DATASETS_CACHE=/home/vault/iwi5/iwi5294h/models/deepseek-ocr2

# ===============================

# Navigate to Script Directory

# ===============================

cd /home/hpc/iwi5/iwi5294h/Abantika/end_to_end_deepseekocrv2/
mkdir -p logs

# ===============================

# Show Info

# ===============================

echo "============================================================"
echo "DOWNLOAD START: $(date)"
echo "============================================================"
echo ""
echo "Python: $(which python3)"
echo "Conda env: $CONDA_PREFIX"
echo "Model cache: $HF_HOME"
echo ""

# Check packages

echo "=== INSTALLED PACKAGES ==="
pip list | grep -E "transformers|tokenizers|einops|torch"
echo ""

# ===============================

# Download Model

# ===============================

echo "=== DOWNLOADING MODEL ==="
python3 -u model_download.py

echo ""
echo "============================================================"
echo "DOWNLOAD END: $(date)"
echo "============================================================"