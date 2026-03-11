#!/usr/bin/env bash

# 最小化测试脚本：用 train_grpo_cl.py + GRPOTrainer 完整流程跑 1 个 domain、2 个 step
# 目的：验证紫东太初 API 作为 User Simulator 的轨迹效果
#
# 用法（单卡，不需要 accelerate 多卡配置）：
#   bash test_train.sh
#
# 轨迹日志输出在：logs/test_zidongtaichu/trajectory_logs/

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/home/houzhiyan/agent-ywy/agent/AGentCL/src:$PYTHONPATH
export CUDA_DEVICE_ORDER=PCI_BUS_ID

# 禁用 W&B（测试不需要）
export WANDB_MODE=disabled

# 单卡运行，不用 DeepSpeed
export CUDA_VISIBLE_DEVICES=0

LOG_DIR=logs/test_zidongtaichu
mkdir -p ${LOG_DIR}

echo "=============================================="
echo "  Test: GRPOTrainer + zidongtaichu User API"
echo "=============================================="
echo "Output dir: ${LOG_DIR}"
echo ""

# 直接用 python 跑（单卡，不需要 accelerate launch）
python /home/houzhiyan/agent-ywy/agent/AGentCL/src/tau2/scripts/train_grpo_cl.py \
    --phase 2 \
    --model_name_or_path /home/houzhiyan/Qwen3-4B \
    --model_dtype bfloat16 \
    --task_order airline \
    --num_steps_per_task 2 \
    --batch_size_per_gpu 1 \
    --gradient_accumulation_steps 1 \
    --num_samples_per_prompt 2 \
    --learning_rate 5e-7 \
    --kl_coef 0.5 \
    --cl_algorithm sequential \
    --max_new_tokens 1024 \
    --temperature 0.7 \
    --seed 42 \
    --user_model gpt_oss_120b \
    --user_api_base "https://cloud.zidongtaichu.com/maas/v1" \
    --user_api_key "vp8ggmuy102xmtpcyf9enr3g" \
    --user_model_temperature 0.0 \
    --log_dir ${LOG_DIR} \
    --save_trajectory_logs \
    --trajectory_log_interval 1 \
    --checkpoint_interval 999 \
    --skip_intermediate_eval \
    --pass_at_k 1 \
    --num_eval_samples 1 \
    --num_eval_tasks 2 \
    --use_flash_attention \
    --gradient_checkpointing \
    --verbose \
    2>&1 | tee ${LOG_DIR}/test_run.log

echo ""
echo "=============================================="
echo "  Test completed!"
echo "  Log: ${LOG_DIR}/test_run.log"
echo "  Trajectories: ${LOG_DIR}/trajectory_logs/"
echo "=============================================="
echo ""
echo "查看轨迹："
echo "  cat ${LOG_DIR}/trajectory_logs/trajectories_readable.txt"
echo "  cat ${LOG_DIR}/trajectory_logs/trajectories.jsonl"
