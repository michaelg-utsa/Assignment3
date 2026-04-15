# Assignment 3: Sequential Instruction Tuning of a Small LLM

**Natural Language Processing — UTSA**  

---

## Setup

### Prerequisites

- Access to UTSA ARC HPC (`login.rc.utsa.edu`)
- UTSA API key for teacher/judge model access
- Python 3.10+

### Environment Setup

SSH into ARC, start an interactive compute session, and run the setup script once:

```bash
ssh your_abc123@arc.utsa.edu
srun -p compute1 -n 1 -t 01:00:00 -c 4 --pty bash
conda activate base
cd /work/your_abc123/assignment3
bash setup_env.sh
```

This creates a conda environment called `llm_finetune` with all dependencies installed.

### Activating the Environment

Every session:

```bash
conda activate llm_finetune
cd /work/your_abc123/assignment3
```

---

## Dependencies

See `requirements.txt` for the full list. Install with:

```bash
pip install -r requirements.txt
```

Key packages: `torch`, `transformers`, `peft`, `trl`, `bitsandbytes`, `openai`, `rouge-score`, `bert-score`.

---

## Reproduction Steps

Run the following steps in order. All training and evaluation jobs are submitted via SLURM. Update `config.yaml` with your API key and paths before running.

### 1 — Prepare Alpaca Data

```bash
python data/prepare_alpaca.py --config config.yaml
```

### 2 — Generate Teacher JSON Data

```bash
sbatch slurm/generate_teacher_data.sh

# Run 4 more times to build up the dataset
python data/generate_more_json.py --config config.yaml  # repeat 4x

# Split into train/eval
python data/split_dataset.py --config config.yaml
```

### 3 — Stage 1 Training

```bash
sbatch slurm/stage1_train.sh
```

### 4 — Stage 2 Training

```bash
sbatch slurm/stage2_train.sh
```

### 5 — Inference

```bash
sbatch slurm/inference.sh
```

### 6 — Metrics Evaluation

```bash
sbatch slurm/metrics_eval.sh
```

### 7 — Judge Evaluation

```bash
sbatch slurm/judge_eval.sh
```

Results are saved to `outputs/metrics_results.json`, `outputs/judge_results.jsonl`, and `outputs/judge_summary.json`.
