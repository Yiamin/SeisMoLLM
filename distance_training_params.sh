#!/bin/bash

# 震中距（Epicentral Distance）训练参数配置
# 这个脚本包含了针对距离估计任务优化的训练参数

# ============================================================================
# 基础配置
# ============================================================================

# 数据集路径（根据实际环境修改）
DATA_PATH="/root/data/Datasets/Diting50hz"

# 日志和检查点保存路径
LOG_BASE="./logs"

# 模型名称
MODEL_NAME="SeisMoLLM_dis"

# 数据集名称
DATASET_NAME="diting_light"

# ============================================================================
# 1. 单GPU 训练 - 标准配置
# ============================================================================
# 推荐用于中等规模实验

train_single_gpu_standard() {
    python main.py \
        --model-name $MODEL_NAME \
        --data $DATA_PATH \
        --dataset-name $DATASET_NAME \
        --mode train_test \
        --epochs 200 \
        --batch-size 300 \
        --base-lr 1e-4 \
        --max-lr 2e-3 \
        --weight_decay 1e-4 \
        --lr-scheduler-mode triangular2 \
        --warmup-steps 1000 \
        --down-steps 2000 \
        --patience 30 \
        --log-step 4 \
        --use-tensorboard True \
        --save-test-results True
}

# ============================================================================
# 2. 单GPU 训练 - 激进配置
# ============================================================================
# 更大的学习率和更强的正则化，收敛更快但可能更不稳定

train_single_gpu_aggressive() {
    python main.py \
        --model-name $MODEL_NAME \
        --data $DATA_PATH \
        --dataset-name $DATASET_NAME \
        --mode train_test \
        --epochs 200 \
        --batch-size 256 \
        --base-lr 2e-4 \
        --max-lr 3e-3 \
        --weight_decay 5e-4 \
        --lr-scheduler-mode exp_range \
        --warmup-steps 1500 \
        --down-steps 2500 \
        --patience 25 \
        --log-step 4 \
        --use-tensorboard True \
        --save-test-results True
}

# ============================================================================
# 3. 单GPU 训练 - 保守配置
# ============================================================================
# 更小的学习率和更弱的正则化，收敛较慢但更稳定

train_single_gpu_conservative() {
    python main.py \
        --model-name $MODEL_NAME \
        --data $DATA_PATH \
        --dataset-name $DATASET_NAME \
        --mode train_test \
        --epochs 250 \
        --batch-size 400 \
        --base-lr 5e-5 \
        --max-lr 1.5e-3 \
        --weight_decay 5e-5 \
        --lr-scheduler-mode triangular \
        --warmup-steps 800 \
        --down-steps 1500 \
        --patience 35 \
        --log-step 4 \
        --use-tensorboard True \
        --save-test-results True
}

# ============================================================================
# 4. 多GPU 训练 - 标准配置（使用torchrun）
# ============================================================================
# 适合使用多个GPU的分布式训练

train_multi_gpu_standard() {
    NUM_GPUS=4
    torchrun --nproc_per_node=$NUM_GPUS main.py \
        --model-name $MODEL_NAME \
        --data $DATA_PATH \
        --dataset-name $DATASET_NAME \
        --mode train_test \
        --epochs 200 \
        --batch-size 300 \
        --base-lr 1e-4 \
        --max-lr 2e-3 \
        --weight_decay 1e-4 \
        --lr-scheduler-mode triangular2 \
        --warmup-steps 1000 \
        --down-steps 2000 \
        --patience 30 \
        --log-step 4 \
        --use-tensorboard True \
        --save-test-results True
}

# ============================================================================
# 5. 恢复训练 - 从检查点继续
# ============================================================================
# 从已保存的模型检查点继续训练

train_resume_from_checkpoint() {
    CHECKPOINT_PATH="path/to/checkpoint/model.pt"
    
    python main.py \
        --model-name $MODEL_NAME \
        --data $DATA_PATH \
        --dataset-name $DATASET_NAME \
        --checkpoint $CHECKPOINT_PATH \
        --mode train_test \
        --epochs 200 \
        --batch-size 300 \
        --base-lr 1e-4 \
        --max-lr 2e-3 \
        --weight_decay 1e-4 \
        --lr-scheduler-mode triangular2 \
        --warmup-steps 1000 \
        --down-steps 2000 \
        --patience 30 \
        --log-step 4 \
        --use-tensorboard True \
        --save-test-results True
}

# ============================================================================
# 6. 仅测试模式
# ============================================================================
# 不进行训练，仅对检查点模型进行测试

test_only() {
    CHECKPOINT_PATH="path/to/checkpoint/model.pt"
    
    python main.py \
        --model-name $MODEL_NAME \
        --data $DATA_PATH \
        --dataset-name $DATASET_NAME \
        --checkpoint $CHECKPOINT_PATH \
        --mode test \
        --batch-size 500 \
        --save-test-results True
}

# ============================================================================
# 7. 数据增强实验配置
# ============================================================================
# 针对距离估计的特殊数据增强参数

train_with_custom_augmentation() {
    python main.py \
        --model-name $MODEL_NAME \
        --data $DATA_PATH \
        --dataset-name $DATASET_NAME \
        --mode train_test \
        --epochs 200 \
        --batch-size 300 \
        --base-lr 1e-4 \
        --max-lr 2e-3 \
        --weight_decay 1e-4 \
        --augmentation True \
        --add-noise-rate 0.3 \
        --add-gap-rate 0.3 \
        --drop-channel-rate 0.3 \
        --scale-amplitude-rate 0.2 \
        --pre-emphasis-rate 0.2 \
        --shift-event-rate 0.1 \
        --lr-scheduler-mode triangular2 \
        --warmup-steps 1000 \
        --down-steps 2000 \
        --patience 30 \
        --log-step 4 \
        --use-tensorboard True \
        --save-test-results True
}

# ============================================================================
# 参数说明
# ============================================================================
# 
# batch-size: 批大小
#   - 256-300: 推荐值，平衡梯度更新频率和计算效率
#   - 更小的值 (128-256): 更频繁的梯度更新，但内存需求小
#   - 更大的值 (400-500): 计算效率高，但梯度更新频率低
#
# base-lr: 学习率的最小值
#   - 1e-4: 标准推荐值
#   - 5e-5: 更保守，用于微调
#   - 2e-4: 更激进，用于从零开始训练
#
# max-lr: 学习率的最大值（循环学习率的峰值）
#   - 2e-3: 标准推荐值
#   - 1.5e-3: 更保守
#   - 3e-3: 更激进
#
# weight_decay: L2正则化系数
#   - 1e-4: 标准推荐值
#   - 5e-5: 较弱的正则化
#   - 5e-4: 较强的正则化（防止过拟合）
#
# lr-scheduler-mode: 学习率调度方式
#   - triangular2: 推荐，周期性衰减
#   - exp_range: 指数范围衰减
#   - triangular: 简单三角形衰减
#
# warmup-steps: 预热步数
#   - 1000: 标准值，占总步数约20-30%
#
# down-steps: 衰减步数
#   - 2000: 标准值，占总步数约40-60%
#
# patience: 早停patience（多少个epoch无改善后停止）
#   - 30: 标准值
#   - 25: 更早停止
#   - 35: 允许更长的训练
#
# ============================================================================
# 使用方法
# ============================================================================
#
# 1. 给脚本执行权限：
#    chmod +x distance_training_params.sh
#
# 2. 运行标准配置：
#    ./distance_training_params.sh train_single_gpu_standard
#
# 3. 运行其他配置：
#    ./distance_training_params.sh train_single_gpu_aggressive
#    ./distance_training_params.sh train_multi_gpu_standard
#    ./distance_training_params.sh train_with_custom_augmentation
#
# ============================================================================

# 默认执行标准配置
if [ $# -eq 0 ]; then
    echo "Usage: $0 {function_name}"
    echo ""
    echo "Available functions:"
    echo "  - train_single_gpu_standard"
    echo "  - train_single_gpu_aggressive"
    echo "  - train_single_gpu_conservative"
    echo "  - train_multi_gpu_standard"
    echo "  - train_resume_from_checkpoint"
    echo "  - test_only"
    echo "  - train_with_custom_augmentation"
    echo ""
    echo "Example:"
    echo "  $0 train_single_gpu_standard"
    exit 1
fi

# 执行指定的函数
$1
