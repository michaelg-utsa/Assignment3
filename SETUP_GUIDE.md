# ARC HPC Setup Guide

## Step 1 — SSH into ARC

```bash
ssh your_abc123@login.rc.utsa.edu
```

Once logged in, check what GPU partitions are available to you:

```bash
sinfo                         # see all partitions
sinfo -o "%P %G %l %D"        # partition, GPU type, time limit, node count
```

Check your storage quotas:

```bash
df -h ~                       # home directory usage
```

---

## Step 2 — Find Pre-Downloaded Models

UTSA HPC likely has large models stored in a shared directory. Check common locations:

```bash
ls /scratch/shared/models/
ls /work/shared/
ls /hpc/group/models/
find / -name "Meta-Llama*" -maxdepth 6 2>/dev/null   # search for Llama
```

> If you can't find the models, ask your TA (Mohammad Bahrami) for the correct shared model path on ARC. This will save you from having to download 70B weights yourself.

---

## Step 3 — Upload Project Files from Your Local Machine

Run these commands **from your local machine** (not on ARC).

### First upload:
```bash
scp -r ./assignment3 your_abc123@login.rc.utsa.edu:~/assignment3
```

### For subsequent updates (faster, only syncs changes):
```bash
rsync -avz --progress ./assignment3/ your_abc123@login.rc.utsa.edu:~/assignment3/
```

### Download results/logs back to your machine:
```bash
rsync -avz your_abc123@login.rc.utsa.edu:~/assignment3/logs/ ./assignment3/logs/
rsync -avz your_abc123@login.rc.utsa.edu:~/assignment3/checkpoints/ ./assignment3/checkpoints/
```

---

## Step 4 — Set Up Conda Environment on ARC

After uploading, run this **on ARC**:

```bash
bash ~/assignment3/setup_env.sh
```

This installs all dependencies into a conda environment called `llm_finetune`.

---

## Step 5 — Test Your Environment Before Submitting Jobs

Run an interactive GPU session first to make sure everything works:

```bash
srun --partition=gpu --gres=gpu:1 --mem=32G --time=00:30:00 --pty bash
```

Once inside the interactive session:

```bash
conda activate llm_finetune
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

If CUDA shows as available, you're ready to submit batch jobs.

---

## Step 6 — Submit Training Jobs

```bash
# From your home directory on ARC:
sbatch ~/assignment3/slurm/stage1_train.sh

# Monitor your jobs:
squeue -u your_abc123

# View output logs in real time:
tail -f ~/assignment3/logs/stage1_<job_id>.out
```
