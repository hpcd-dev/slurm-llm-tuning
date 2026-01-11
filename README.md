# slurm-peft

Train a causal LLM on Slurm using QLoRA (4-bit) with PEFT + TRL SFTTrainer on 2 RTX3090's. The provided Slurm script sets up caches, creates a venv, writes an Accelerate config, and launches multi-GPU training.

## Project layout
- `train.py`: QLoRA + LoRA SFT training script (Mistral-7B + UltraChat by default).
- `script.sbatch`: Slurm job script to run training with `accelerate` on 2 GPUs.

## Requirements
- Slurm cluster with CUDA GPUs (defaults assume 2 GPUs).
- Python 3.9+ and CUDA-compatible `torch` install.
- Network access on the compute node to pull model/dataset on first run.

## Quick start
1) Install hpc and add your cluster:

```bash
# install hpc from Homebrew:
brew install hpcd-dev/hpc/hpc

# Interactively add your cluster:
hpc cluster add

```
2) Submit the job:

```bash
# This will give you a job id
hpc job submit <cluster name> .
```

3) Monitor logs:

```bash
hpc job logs <job id>
```

## What the job does
- Creates caches under the submit directory (`$SLURM_SUBMIT_DIR/hf`) to avoid home quota.
- Creates/uses a persistent venv at `$SLURM_SUBMIT_DIR/venvs/mistral-qlora`.
- Installs training dependencies (torch, transformers, datasets, accelerate, peft, trl, bitsandbytes).
- Writes a non-interactive Accelerate config (`accelerate_config.yaml`).
- Runs `accelerate launch train.py` with the defaults below.

## Default training parameters
From `script.sbatch` and `train.py`:
- Model: `mistralai/Mistral-7B-v0.1`
- Dataset: `HuggingFaceH4/ultrachat_200k`, split `train_sft`
- Max samples: `60000`
- Max sequence length: `1024`
- LoRA: r=16, alpha=32, dropout=0.05, target modules `q_proj,k_proj,v_proj,o_proj`
- Trainer: batch size 1, grad accum 32, bf16, cosine LR, 1 epoch

## Customize
Edit `script.sbatch` to change resources or training args:

```bash
MODEL="mistralai/Mistral-7B-v0.1"
DATASET="HuggingFaceH4/ultrachat_200k"
SPLIT="train_sft"
MAX_SAMPLES=60000
MAX_SEQ_LEN=1024
OUT_DIR="${WORKDIR}/mistral7b-ultrachat-qlora"
```


## Outputs
- LoRA adapters and tokenizer are saved under `OUT_DIR` (default: `mistral7b-ultrachat-qlora`).
- Logs are written to `mistral7b_qlora_sft-<job_id>.out` / `.err` by Slurm.

## Notes
- The training script converts UltraChat-style conversations into Mistral Instruct format.
- If your cluster blocks outbound access, pre-download the model/dataset or mirror them locally into the appropriate hf directory: hpc submit will handle its transfers to cluster!
