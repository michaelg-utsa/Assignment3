#!/bin/bash
# sync.sh — Run this from your LOCAL machine to push/pull files to/from ARC.
# Usage:
#   bash sync.sh push     → upload project to ARC
#   bash sync.sh pull     → download logs and checkpoints from ARC
#   bash sync.sh status   → check your running jobs on ARC

ARC_USER="vkr444"                          # ← change this
ARC_HOST="arc.utsa.edu"
REMOTE_DIR="/work/vkr444/assignment3"
LOCAL_DIR="$(dirname "$0")"                     # directory this script is in

case "$1" in
  push)
    echo "=== Uploading project to ARC ==="
    rsync -avz --progress \
      --exclude '.git' \
      --exclude '__pycache__' \
      --exclude '*.pyc' \
      --exclude 'checkpoints/' \
      --exclude 'logs/' \
      "$LOCAL_DIR/" \
      "$ARC_USER@$ARC_HOST:$REMOTE_DIR/"
    echo "Done."
    ;;

  pull)
    echo "=== Downloading logs and checkpoints from ARC ==="
    rsync -avz --progress \
      "$ARC_USER@$ARC_HOST:$REMOTE_DIR/logs/" \
      "$LOCAL_DIR/logs/"
    rsync -avz --progress \
      "$ARC_USER@$ARC_HOST:$REMOTE_DIR/data/" \
      "$LOCAL_DIR/data/"
    echo "Done. Checkpoints are large — download manually if needed:"
    echo "  scp -r $ARC_USER@$ARC_HOST:$REMOTE_DIR/checkpoints ./checkpoints"
    ;;

  status)
    echo "=== Your jobs on ARC ==="
    ssh "$ARC_USER@$ARC_HOST" "squeue -u $ARC_USER"
    ;;

  *)
    echo "Usage: bash sync.sh [push|pull|status]"
    exit 1
    ;;
esac
