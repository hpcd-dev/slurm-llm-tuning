#!/bin/bash
#SBATCH --job-name=mistral7b_qlora_sft
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
## Optional (uncomment / edit for your cluster):
##SBATCH --partition=gpu
##SBATCH --account=default
##SBATCH --constraint=rtx3090

set -euo pipefail

echo "Job started on $(hostname) at $(date)"
echo "SLURM_JOB_ID=$SLURM_JOB_ID"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"

# ----------------------------
# 1. Paths / caches (avoid home quota)
# ----------------------------
WORKDIR="${SLURM_SUBMIT_DIR}"

echo "WORKDIR=${WORKDIR}"
cd "$WORKDIR"

export HF_HOME="${WORKDIR}/hf"
export TRANSFORMERS_CACHE="${HF_HOME}/transformers"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export HUGGINGFACE_HUB_CACHE="${HF_HOME}/hub"
mkdir -p "$HF_HOME" "$TRANSFORMERS_CACHE" "$HF_DATASETS_CACHE" "$HUGGINGFACE_HUB_CACHE"

export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

# ----------------------------
# 2. Python venv + deps (persistent across jobs)
# ----------------------------
VENV_DIR="${WORKDIR}/venvs/mistral-qlora"
PYTHON_BIN="${PYTHON_BIN:-python3}"

if [[ ! -d "$VENV_DIR" ]]; then
	echo "Creating venv at $VENV_DIR"
	"$PYTHON_BIN" -m venv "$VENV_DIR"
fi

# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"

python -m pip install -U pip wheel setuptools

# Install training deps (pin lightly for stability; adjust if your cluster needs)
python -m pip install -U \
	"torch" \
	"transformers>=4.39" \
	"datasets>=2.18" \
	"accelerate>=0.27" \
	"peft>=0.10" \
	"trl>=0.8" \
	"bitsandbytes" \
	"sentencepiece"

python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda); print('gpus', torch.cuda.device_count())"

# ----------------------------
# 3. Accelerate config (non-interactive)
# ----------------------------
ACC_CFG="${WORKDIR}/accelerate_config.yaml"
cat >"$ACC_CFG" <<'YAML'
compute_environment: LOCAL_MACHINE
distributed_type: MULTI_GPU
mixed_precision: bf16
downcast_bf16: 'no'
num_processes: 2
num_machines: 1
machine_rank: 0
main_process_port: 29500
main_training_function: main
use_cpu: false
YAML

export ACCELERATE_CONFIG_FILE="$ACC_CFG"
echo "Wrote accelerate config to $ACC_CFG"
cat "$ACC_CFG"

# ----------------------------
# 4. Launch training
# ----------------------------

MODEL="mistralai/Mistral-7B-v0.1"
DATASET="HuggingFaceH4/ultrachat_200k"
SPLIT="train_sft"
MAX_SAMPLES=60000
MAX_SEQ_LEN=1024
OUT_DIR="${WORKDIR}/mistral7b-ultrachat-qlora"

echo "Launching training..."
echo "OUT_DIR=$OUT_DIR"

accelerate launch --config_file "$ACC_CFG" train.py \
	--model "$MODEL" \
	--dataset "$DATASET" \
	--split "$SPLIT" \
	--max_samples "$MAX_SAMPLES" \
	--max_seq_len "$MAX_SEQ_LEN" \
	--out "$OUT_DIR"

echo "Job finished at $(date)"
echo "Artifacts saved under: $OUT_DIR"
