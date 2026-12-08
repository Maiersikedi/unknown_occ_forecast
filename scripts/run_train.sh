#!/bin/bash
# 服务器端 UOF 训练启动模板（共享机器礼仪版）：
#   1) nvidia-smi 检查空闲卡（别人在用就别抢）
#   2) CUDA_VISIBLE_DEVICES 只暴露空闲卡
#   3) nohup 后台 + 日志，方便随时看进度不占终端
# 用法：bash scripts/run_train.sh [--epochs 40] [--run-id uof_s1_first]
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
CONFIG=configs/train_occ3d.yaml
DATASET_DIR="$1"
shift || true
EXTRA=( "$@" )

echo "== 当前 GPU 占用 =="
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv
echo "== 建议：只用 memory.used < 500 MiB 的空闲卡 =="
echo "== 手动指定：CUDA_VISIBLE_DEVICES=2 bash scripts/run_train.sh <dataset_dir> --epochs 40 =="

RUN_ID="uof_s1_$(date +%Y%m%d_%H%M%S)"
LOG="/home/hezhh/uof_s1_logs/${RUN_ID}.log"
mkdir -p /home/hezhh/uof_s1_logs

nohup env CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
  $PY -m uof.cli.train --config "$CONFIG" --dataset-dir "$DATASET_DIR" \
  --run-id "$RUN_ID" "${EXTRA[@]}" > "$LOG" 2>&1 &
echo "launched pid=$!  run_id=$RUN_ID"
echo "log: $LOG"
echo "watch: tail -f $LOG"