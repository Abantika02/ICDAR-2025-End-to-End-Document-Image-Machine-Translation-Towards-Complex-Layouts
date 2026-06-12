#!/bin/bash -l
#
# SLURM Job Script for Optuna Hyperparameter Optimization of FixMatch Model
#
# ===============================
# SLURM Directives
# ===============================
#SBATCH --account=iwi5
#SBATCH --gres=gpu:rtx3080:1               # Request 1 NVIDIA A100 GPU
#SBATCH --partition=rtx3080              # Specify the GPU partition
#SBATCH --time=24:00:00                 # Maximum runtime of 24 hours
#SBATCH --export=NONE                   # Do not export current environment variables
#SBATCH --job-name=data         # Job name
#SBATCH --output=/home/hpc/iwi5/iwi5294h/Abantika/end_to_end_mistral/logs/mistral_zeroshot_end_to_end.out      # Standard output log file (%j expands to job ID)
#SBATCH --error=/home/hpc/iwi5/iwi5294h/Abantika/end_to_end_mistral/logs/mistral_zeroshot_end_to_end.err       # Standard error log file (%j expands to job ID)

# ===============================
# Environment Configuration
# ===============================

# Set HTTP and HTTPS proxies if required (uncomment and modify if needed)
export HTTP_PROXY=http://proxy:80
export HTTPS_PROXY=http://proxy:80

# Unset SLURM_EXPORT_ENV to prevent SLURM from exporting environment variables
unset SLURM_EXPORT_ENV

# Load the necessary modules
module load python/3.12-conda        # Load Python Anaconda module

# Activate the Conda environment
conda activate /home/woody/iwi5/iwi5294h/software/private/conda/envs/ocr_env  # Replace with your Conda environment path

# ===============================
# Navigate to Script Directory
# ===============================
cd /home/hpc/iwi5/iwi5294h/Abantika/end_to_end_mistral/  # Replace with your script directory path

# --- Load Mistral key from your .env.save (keeps your file name) ---
# Expecting a line like: MISTRAL_API_KEY=xxxxxxxx
if [ -f ".env.save" ]; then
  set -a
  source .env.save
  set +a
else
  echo "❌ .env.save not found in $(pwd)"
  exit 1
fi

# --- Quick debug info in .out ---
echo "=== DEBUG ==="
which python3 || true
python3 -V || true
echo "MISTRAL_API_KEY loaded? " $([ -n "$MISTRAL_API_KEY" ] && echo YES || echo NO)
echo "Working dir: $(pwd)"
echo "============="

# ===============================
# Execute the Python Training Script
# ===============================

# Run the Optuna-based FixMatch HPO Python script with necessary arguments
python3 -u mistral_zeroshot.py