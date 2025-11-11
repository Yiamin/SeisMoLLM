# 震中距估计模型训练参数调优指南

## 快速开始

最快的改进方式（推荐先尝试）：

```bash
# 使用改进的参数训练
python main.py \
    --model-name SeisMoLLM_dis \
    --data /path/to/data \
    --batch-size 300 \
    --base-lr 1e-4 \
    --max-lr 2e-3 \
    --weight_decay 1e-4 \
    --lr-scheduler-mode triangular2 \
    --epochs 200
```

这个配置包含了本改进方案的核心要点：
- ✅ 改变损失函数：HuberLoss → MSELoss （在 config.py 中已更新）
- ✅ 增强回归头：使用 HeadRegressionEnhanced （在 SeisMoLLM.py 中已实现）
- ✅ 改进激活函数：缩放因子 500 → 1000
- ✅ 优化学习率：base_lr 从 8e-5 增加到 1e-4
- ✅ 加入正则化：weight_decay 从 0 增加到 1e-4

---

## 详细参数说明

### 1. Batch Size（批大小）

**当前参数**：`--batch-size 500`
**推荐参数**：`--batch-size 256-300`

**影响分析**：
- 更小的批大小（256-300）
  - ✅ 梯度更新更频繁（每个epoch更新150-200次 vs 100次）
  - ✅ 随机性更强，跳出局部最小值能力强
  - ✅ 显存需求更低
  - ❌ 训练时间可能更长
  - ❌ 梯度噪声更大

- 更大的批大小（400-500）
  - ✅ 梯度估计更稳定
  - ✅ 计算吞吐量高
  - ❌ 梯度更新频率低
  - ❌ 可能卡在局部最小值

**选择建议**：
| 场景 | 推荐值 | 原因 |
|------|------|------|
| 性能优先 | 256 | 最频繁的梯度更新 |
| 平衡优先 | 300 | 折中方案 |
| 稳定性优先 | 400 | 更稳定的梯度 |
| 快速实验 | 500+ | 计算最快 |

**实验建议**：逐个尝试 [256, 300, 400, 500]，观察训练曲线

---

### 2. Learning Rate - Base LR（基础学习率）

**当前参数**：`--base-lr 8e-5`
**推荐参数**：`--base-lr 1e-4`
**范围**：`1e-5` 到 `5e-4`

**影响分析**：
- base_lr 是循环学习率的下界
- 决定了最保守学习步长的大小
- 过低：收敛极慢，可能卡在次优解
- 过高：梯度不稳定，训练波动

**选择建议**：

| Base LR | 特点 | 适用场景 |
|---------|------|---------|
| 5e-5 | 非常保守 | 微调预训练模型 |
| 1e-4 | 标准值 | **推荐** 一般训练 |
| 2e-4 | 较激进 | 数据充足，快速收敛 |
| 5e-4 | 激进 | 小规模快速实验 |

**为什么增加base_lr？**
- 原值8e-5太低，导致收敛缓慢
- 增加到1e-4可以加速早期收敛
- 仍然足够保守，不会导致训练不稳定

**调试方法**：
```bash
# 进行学习率搜索实验
for lr in 5e-5 1e-4 2e-4 5e-4; do
    python main.py \
        --model-name SeisMoLLM_dis \
        --base-lr $lr \
        --epochs 50  # 先用少量epoch快速测试
done
```

---

### 3. Learning Rate - Max LR（最大学习率）

**当前参数**：`--max-lr 1e-3`
**推荐参数**：`--max-lr 2e-3`
**范围**：`5e-4` 到 `5e-3`

**影响分析**：
- max_lr 是循环学习率的峰值
- 决定了学习的"勇敢程度"
- 过低：优化不充分
- 过高：训练不稳定，loss震荡

**关键指标**：
- max_lr / base_lr 的比值应该在 **10-50** 之间
  - 推荐值：20-30
  - 当前配置：1e-3 / 8e-5 ≈ 12.5 （偏低）
  - 改进配置：2e-3 / 1e-4 = 20 （更好）

**选择建议**：

| Max LR | 特点 | 适用场景 |
|--------|------|---------|
| 5e-4 | 保守 | 数据质量差 |
| 1e-3 | 标准 | 一般情况 |
| 1.5e-3 | 较激进 | 数据充足 |
| 2e-3 | **推荐** | 改进标准配置 |
| 3e-3 | 激进 | 数据充足且噪声少 |

---

### 4. Learning Rate Scheduler（学习率调度器）

**当前参数**：`--lr-scheduler-mode exp_range`
**推荐参数**：`--lr-scheduler-mode triangular2`

**三种调度器对比**：

```
学习率曲线示意

triangular:
  |\     |\     |\     |\
  | \   | \   | \   | \
  |  \ |  \ |  \ |  \ |
  |   \|   \|   \|   \|
        - 两倍周期线性变化

triangular2:
  |\      |    |
  | \     |    |  |\
  |  \   |    | | \
  |   \ |     ||  \
        - 逐周期衰减（推荐）

exp_range:
      ~~~ ~~ ~
    ~~     ~~
  ~~
        - 指数衰减，快速冷却
```

**特点对比**：

| 调度器 | 收敛速度 | 稳定性 | 最终效果 | 推荐度 |
|--------|---------|--------|---------|--------|
| triangular | 中等 | 中等 | 中等 | ⭐⭐ |
| triangular2 | 稍慢 | 高 | 好 | ⭐⭐⭐⭐⭐ |
| exp_range | 快 | 低 | 不稳定 | ⭐⭐ |

**为什么推荐triangular2？**
- 周期性学习率使模型能跳出局部最小值
- 逐周期衰减确保最终收敛
- 对距离估计这种复杂任务最稳定

---

### 5. Weight Decay（权重衰减/L2正则化）

**当前参数**：`--weight_decay 0.0`
**推荐参数**：`--weight_decay 1e-4`
**范围**：`1e-5` 到 `1e-3`

**影响分析**：
- 加入L2正则化项：Loss = MSE_loss + λ * ||W||²
- 防止权重过大，减少过拟合
- 过低：对过拟合防控不足
- 过高：约束过强，欠拟合

**选择建议**：

| Weight Decay | 特点 | 适用场景 |
|--------------|------|---------|
| 0.0 | 无正则化 | 数据充足且质量好 |
| 5e-5 | 极弱 | 轻微过拟合 |
| 1e-4 | 标准 | **推荐** 一般情况 |
| 5e-4 | 中等 | 明显过拟合 |
| 1e-3 | 强 | 严重过拟合 |

**过拟合的症状**：
- 训练loss持续下降，验证loss上升
- 训练和验证指标差距 > 10%

**欠拟合的症状**：
- 训练loss本身就很大
- 训练loss下降缓慢

---

### 6. Warmup Steps（预热步数）

**当前参数**：`--warmup-steps 2000`
**推荐参数**：`--warmup-steps 1000`
**范围**：`500` 到 `5000`

**影响分析**：
- 预热阶段学习率从 base_lr 线性增加到 max_lr
- 让模型在低学习率下逐步适应
- 太短：可能错过有用的低学习率阶段
- 太长：早期学习太慢

**计算建议**：
- warmup_steps ≈ 总步数的 10-20%
- 对于 ~50000 总步数的训练：
  - 可选：5000-10000
  - 推荐：1000-2000

**选择建议**：
- 数据充足：短预热 (500-1000)
- 数据有限：长预热 (2000-3000)

---

### 7. Down Steps（衰减步数）

**当前参数**：`--down-steps 3000`
**推荐参数**：`--down-steps 2000`

**影响分析**：
- 衰减阶段学习率从 max_lr 线性下降回 base_lr
- 长衰减：逐步"冷却"，最后微调
- 短衰减：快速收敛

**计算建议**：
- down_steps ≈ 总步数的 30-50%
- warmup + down ≈ 40-70% 的总步数

---

### 8. 其他重要参数

#### Epochs（总轮数）
```bash
--epochs 200  # 对距离任务足够
```
- 可根据早停结果调整
- 建议设置较高，依靠早停机制

#### Patience（早停耐心值）
```bash
--patience 30  # 30个epoch无改善后停止
```
- 太小：可能过早停止
- 太大：浪费计算资源
- 建议：20-30

#### In-samples（输入样本长度）
```bash
--in-samples 8192  # 默认值
```
- 对距离任务可以尝试更长的序列
- 增加可能改进效果，但增加显存

---

## 完整参数组合推荐

### 方案 A：标准平衡方案（推荐）
```bash
python main.py \
    --model-name SeisMoLLM_dis \
    --batch-size 300 \
    --base-lr 1e-4 \
    --max-lr 2e-3 \
    --weight_decay 1e-4 \
    --lr-scheduler-mode triangular2 \
    --warmup-steps 1000 \
    --down-steps 2000 \
    --epochs 200 \
    --patience 30
```
**特点**：折衷性能、稳定性和计算效率

### 方案 B：激进方案（快速收敛）
```bash
python main.py \
    --model-name SeisMoLLM_dis \
    --batch-size 256 \
    --base-lr 2e-4 \
    --max-lr 3e-3 \
    --weight_decay 5e-4 \
    --lr-scheduler-mode triangular2 \
    --warmup-steps 800 \
    --down-steps 1500 \
    --epochs 150 \
    --patience 25
```
**特点**：收敛快，但可能不稳定

### 方案 C：保守方案（最稳定）
```bash
python main.py \
    --model-name SeisMoLLM_dis \
    --batch-size 400 \
    --base-lr 5e-5 \
    --max-lr 1.5e-3 \
    --weight_decay 5e-5 \
    --lr-scheduler-mode triangular2 \
    --warmup-steps 1500 \
    --down-steps 2500 \
    --epochs 250 \
    --patience 35
```
**特点**：最稳定，但收敛慢

---

## 参数调优工作流

### 步骤1：快速基准测试（10分钟）
```bash
# 使用小数据和少epoch快速测试
python main.py \
    --model-name SeisMoLLM_dis \
    --batch-size 300 \
    --base-lr 1e-4 \
    --max-lr 2e-3 \
    --weight_decay 1e-4 \
    --epochs 20  # 只训练20个epoch
```

### 步骤2：学习率搜索（1-2小时）
```bash
# 根据Step1结果，测试不同的学习率
for base_lr in 5e-5 1e-4 2e-4; do
    for max_lr in 1e-3 2e-3 3e-3; do
        python main.py \
            --model-name SeisMoLLM_dis \
            --base-lr $base_lr \
            --max-lr $max_lr \
            --epochs 50
    done
done
```

### 步骤3：正则化调优（1-2小时）
```bash
# 根据Step2结果，测试不同的weight_decay
for wd in 5e-5 1e-4 5e-4 1e-3; do
    python main.py \
        --model-name SeisMoLLM_dis \
        --base-lr 1e-4 \
        --max-lr 2e-3 \
        --weight_decay $wd \
        --epochs 100
done
```

### 步骤4：完整训练（3-36小时）
```bash
# 使用找到的最佳参数进行完整训练
python main.py \
    --model-name SeisMoLLM_dis \
    --base-lr 1e-4 \
    --max-lr 2e-3 \
    --weight_decay 1e-4 \
    --epochs 200 \
    --batch-size 300
```

---

## 故障排除

### 问题1：Loss不下降或震荡
**可能原因**：学习率过高
**解决方案**：
```bash
# 降低max_lr
--max-lr 1.5e-3  # 减少50%

# 或增加warmup
--warmup-steps 2000
```

### 问题2：收敛太慢
**可能原因**：学习率过低
**解决方案**：
```bash
# 增加base_lr和max_lr
--base-lr 2e-4 \
--max-lr 2.5e-3

# 或减小batch_size
--batch-size 200
```

### 问题3：过拟合（训练好但测试差）
**可能原因**：正则化不足
**解决方案**：
```bash
# 增加weight_decay
--weight_decay 5e-4

# 或增加dropout
--augmentation True \
--add-noise-rate 0.5
```

### 问题4：显存不足
**解决方案**：
```bash
# 减小batch_size
--batch-size 128

# 或减小输入长度
--in-samples 4096
```

---

## 监控指标

### 关键指标
- **训练Loss**：应该逐步下降
- **验证Loss**：应该逐步下降，不应该上升
- **测试MAE**：平均绝对误差（距离km）
- **测试RMSE**：均方根误差（距离km）

### 好的训练迹象
✅ 训练Loss: 从3.0降到0.5
✅ 验证Loss: 从2.8降到0.6
✅ 训练和验证Loss趋势一致
✅ 测试MAE: < 50 km
✅ 测试RMSE: < 80 km

### 坏的训练迹象
❌ Loss无法下降或上升
❌ Loss震荡（上下波动）
❌ 训练Loss远低于验证Loss
❌ 测试MAE: > 150 km
❌ 某个epoch后Loss爆炸

---

## TensorBoard 可视化

```bash
# 启动TensorBoard查看训练过程
tensorboard --logdir ./logs

# 关键观察指标
# - Loss curves
# - Learning rate schedule
# - Metric trends
```

---

## 参考

- 原始配置：`config.py` 第233-242行
- 模型代码：`models/SeisMoLLM.py` 第487-543行  
- 训练脚本：`training/train.py`
- 优化器设置：`main.py` 第139-159行

