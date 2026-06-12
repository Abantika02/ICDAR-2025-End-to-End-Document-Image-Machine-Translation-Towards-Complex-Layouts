#!/bin/bash -l
#
# SLURM Job Script for Optuna Hyperparameter Optimization of FixMatch Model
#
# ===============================
# SLURM Directives
# ===============================
#SBATCH --account=iwi5
#SBATCH --gres=gpu:rtx3080:1               # Request 1 NVIDIA A100 GPU
#SBATCH --partition=rtx3080                # Specify the GPU partition
#SBATCH --time=05:00:00                 # Maximum runtime of 24 hours
#SBATCH --export=NONE                   # Do not export current environment variables
#SBATCH --job-name=data         # Job name
#SBATCH --output=/home/hpc/iwi5/iwi5294h/Abantika/end_to_end_deepseekocrv2/logs/deepseekocrv2_end_to_end_bleu_score_phase1_v2.out      # Standard output log file (%j expands to job ID)
#SBATCH --error=/home/hpc/iwi5/iwi5294h/Abantika/end_to_end_deepseekocrv2/logs/deepseekocrv2_end_to_end_bleu_score_phase1_v2.err       # Standard error log file (%j expands to job ID)

# ===============================
# Environment Configuration
# ===============================

# Set HTTP and HTTPS proxies if required (uncomment and modify if needed)
# export HTTP_PROXY=http://proxy:80
# export HTTPS_PROXY=http://proxy:80

# Unset SLURM_EXPORT_ENV to prevent SLURM from exporting environment variables
unset SLURM_EXPORT_ENV

# Load the necessary modules
module load python/3.12-conda        # Load Python Anaconda module

# Activate the Conda environment
conda activate /home/woody/iwi5/iwi5294h/software/private/conda/envs/ocr_env  # Replace with your Conda environment path

# ===============================
# Navigate to Script Directory
# ===============================
cd /home/hpc/iwi5/iwi5294h/Abantika/end_to_end_deepseekocrv2/  # Replace with your script directory path

# ===============================
# Execute the Python Training Script
# ===============================

# Run the Optuna-based FixMatch HPO Python script with necessary arguments
python3 -u bleu_score_phase1.py