# 震中距估计训练实验日志

## 实验1：基准测试（原始配置）

**日期**：YYYY-MM-DD
**目标**：建立性能基准

### 参数配置
```
模型：SeisMoLLM_dis (原始)
损失函数：HuberLoss
激活函数：ScaledActivation(Sigmoid, 500)
输出头：HeadRegression (基础版)
数据集：DiTing
批大小：500
基础学习率：8e-5
最大学习率：1e-3
学习率调度：exp_range
权重衰减：0.0
```

### 训练结果
```
最终训练Loss：___
最终验证Loss：___
测试MAE（km）：___
测试RMSE（km）：___
测试R²：___
训练时间：___ 小时
```

### 关键观察
- [ ] Loss稳定下降
- [ ] 无梯度爆炸
- [ ] 无明显过拟合
- [ ] 其他：___

### 问题记录
- 问题1：___
- 问题2：___

---

## 实验2：改进配置 - 基础优化

**日期**：YYYY-MM-DD
**目标**：使用推荐参数测试改进效果

### 参数配置
```
模型：SeisMoLLM_dis (改进版)
损失函数：MSELoss ⭐
激活函数：ScaledActivation(Sigmoid, 1000) ⭐
输出头：HeadRegressionEnhanced ⭐
数据集：DiTing
批大小：300 ⭐
基础学习率：1e-4 ⭐
最大学习率：2e-3 ⭐
学习率调度：triangular2 ⭐
权重衰减：1e-4 ⭐
```

### 训练结果
```
最终训练Loss：___
最终验证Loss：___
测试MAE（km）：___
测试RMSE（km）：___
测试R²：___
训练时间：___ 小时
```

### 性能对比
```
指标          原始配置    改进配置    改进率
验证Loss      ___         ___         ___
测试MAE       ___         ___         ___
测试RMSE      ___         ___         ___
训练时间      ___         ___         ___
```

### 关键观察
- [ ] Loss下降更快
- [ ] 验证效果更好
- [ ] 无过拟合
- [ ] 其他：___

### 问题记录
- 问题1：___
- 问题2：___

---

## 实验3：激进优化

**日期**：YYYY-MM-DD
**目标**：测试更激进的参数设置

### 参数配置
```
模型：SeisMoLLM_dis (改进版)
损失函数：MSELoss
激活函数：ScaledActivation(Sigmoid, 1000)
输出头：HeadRegressionEnhanced
数据集：DiTing
批大小：256
基础学习率：2e-4
最大学习率：3e-3
学习率调度：triangular2
权重衰减：5e-4
```

### 训练结果
```
最终训练Loss：___
最终验证Loss：___
测试MAE（km）：___
测试RMSE（km）：___
测试R²：___
训练时间：___ 小时
早停Epoch：___
```

### 性能对比
```
指标          推荐配置    激进配置    变化
验证Loss      ___         ___         ___
测试MAE       ___         ___         ___
测试RMSE      ___         ___         ___
```

### 关键观察
- [ ] 收敛更快
- [ ] 最终效果更好
- [ ] 训练不稳定（Loss震荡）
- [ ] 其他：___

### 问题记录
- 问题1：___
- 问题2：___

---

## 实验4：激进优化 - 调整版

**日期**：YYYY-MM-DD
**目标**：基于实验3的结果进行微调

### 参数配置
```
模型：SeisMoLLM_dis (改进版)
损失函数：MSELoss
激活函数：ScaledActivation(Sigmoid, 1000)
输出头：HeadRegressionEnhanced
数据集：DiTing
批大小：___
基础学习率：___
最大学习率：___
学习率调度：___
权重衰减：___
```

### 训练结果
```
最终训练Loss：___
最终验证Loss：___
测试MAE（km）：___
测试RMSE（km）：___
测试R²：___
训练时间：___ 小时
```

### 性能对比
```
指标          实验2       实验4       改进率
验证Loss      ___         ___         ___
测试MAE       ___         ___         ___
测试RMSE      ___         ___         ___
```

### 关键观察
- [ ] 效果稳定
- [ ] 超过推荐配置
- [ ] 仍有改进空间
- [ ] 其他：___

---

## 实验5：数据增强测试

**日期**：YYYY-MM-DD
**目标**：评估数据增强对距离估计的影响

### 参数配置
```
模型：SeisMoLLM_dis (改进版)
基础学习率：1e-4
最大学习率：2e-3
权重衰减：1e-4
数据增强设置：
  - add-noise-rate：0.3
  - add-gap-rate：0.3
  - drop-channel-rate：0.3
  - scale-amplitude-rate：0.2
  - pre-emphasis-rate：0.2
```

### 训练结果
```
最终训练Loss：___
最终验证Loss：___
测试MAE（km）：___
测试RMSE（km）：___
测试R²：___
```

### 性能对比
```
指标          无增强      有增强      变化
验证Loss      ___         ___         ___
测试MAE       ___         ___         ___
过拟合程度    ___         ___         ___
```

### 关键观察
- [ ] 增强有帮助
- [ ] 增强反而降低性能
- [ ] 效果相差不大
- [ ] 其他：___

---

## 实验6：架构实验 - 输出头对比

**日期**：YYYY-MM-DD
**目标**：比较不同输出头的效果

### 对比配置

#### 配置A：基础回归头
```
输出头：HeadRegression
Conv层数：2
Linear层数：1
```

#### 配置B：增强回归头
```
输出头：HeadRegressionEnhanced
Conv层数：3
Linear层数：4
Dropout率：0.3
MLP比：4
```

### 训练结果对比
```
指标              HeadRegression  HeadRegressionEnhanced  改进
验证Loss          ___             ___                    ___
测试MAE           ___             ___                    ___
测试RMSE          ___             ___                    ___
参数数量          ___             ___                    ___
训练时间          ___             ___                    ___
```

### 关键观察
- [ ] 增强头显著改进
- [ ] 改进不明显
- [ ] 增强头过复杂（过拟合）
- [ ] 其他：___

---

## 实验7：多任务学习影响

**日期**：YYYY-MM-DD
**目标**：评估多任务学习中距离估计的权重

### 参数配置
```
单任务：SeisMoLLM_dis （仅距离）
多任务：SeisMoLLM_multi （距离+震级+方位角等）
```

### 训练结果

#### 单任务（仅距离）
```
测试MAE：___
测试RMSE：___
测试R²：___
```

#### 多任务（距离+其他）
```
测试MAE（距离）：___
测试RMSE（距离）：___
测试R²（距离）：___
测试MAE（震级）：___
测试准确率（方位角）：___
```

### 关键观察
- [ ] 单任务效果更好
- [ ] 多任务同样优秀
- [ ] 多任务反而更稳定
- [ ] 其他：___

---

## 实验8：损失函数对比

**日期**：YYYY-MM-DD
**目标**：比较不同损失函数的效果

### 对比配置

#### 配置A：MSELoss
```python
"loss": MSELoss
```

#### 配置B：HuberLoss
```python
"loss": HuberLoss
```

#### 配置C：组合损失
```python
"loss": partial(ConbinationLoss,
                losses=[MSELoss, HuberLoss],
                losses_weights=[0.7, 0.3])
```

#### 配置D：MousaviLoss（不确定性）
```python
"loss": MousaviLoss
```

### 训练结果对比
```
损失函数                验证Loss    测试MAE    测试RMSE   收敛速度
MSELoss                ___         ___        ___        ___
HuberLoss              ___         ___        ___        ___
组合损失               ___         ___        ___        ___
MousaviLoss            ___         ___        ___        ___
```

### 关键观察
- [ ] MSELoss最优
- [ ] HuberLoss最稳定
- [ ] 组合损失综合最好
- [ ] 其他：___

### 推荐
**最佳损失函数**：___ （理由：___）

---

## 实验9：学习率调度对比

**日期**：YYYY-MM-DD
**目标**：比较不同学习率调度方式

### 对比配置

| 调度方式 | 参数 |
|---------|------|
| triangular | `--lr-scheduler-mode triangular` |
| triangular2 | `--lr-scheduler-mode triangular2` |
| exp_range | `--lr-scheduler-mode exp_range` |

### 训练结果对比
```
调度方式      验证Loss    测试MAE    收敛稳定性    推荐
triangular    ___         ___        ___           
triangular2   ___         ___        ___           ⭐
exp_range     ___         ___        ___           
```

### 关键观察
- [ ] triangular2最稳定
- [ ] exp_range收敛最快
- [ ] triangular综合最优
- [ ] 其他：___

---

## 最终建议总结

### 最优参数组合
```bash
python main.py \
    --model-name SeisMoLLM_dis \
    --batch-size __ \
    --base-lr __ \
    --max-lr __ \
    --weight_decay __ \
    --lr-scheduler-mode __ \
    --epochs __ \
    --patience __
```

### 性能指标
- 训练Loss：___
- 验证Loss：___
- 测试MAE：___ km
- 测试RMSE：___ km
- 测试R²：___

### 关键改进点
1. ___（改进率：___）
2. ___（改进率：___）
3. ___（改进率：___）

### 总体改进
```
原始配置 → 最优配置
测试MAE：___ km → ___ km （改进 ___%）
测试RMSE：___ km → ___ km （改进 ___%）
```

### 其他建议
- ___
- ___
- ___

---

## 附注

### 使用本日志的方法
1. 为每个实验创建一个副本
2. 填写参数和结果
3. 记录关键观察
4. 对比不同实验的结果
5. 总结最优配置

### 关键指标说明
- **MAE (Mean Absolute Error)**：平均绝对误差，单位km
- **RMSE (Root Mean Square Error)**：均方根误差，单位km
- **R²**：决定系数，1为完美，0为随机
- **收敛速度**：到达最优解所需的epoch数
- **稳定性**：训练曲线的平稳程度

### 期望改进目标
```
如果原始配置的测试MAE为 X km，则：
- 保守改进目标：X × 0.95 km（改进5%）
- 标准改进目标：X × 0.90 km（改进10%）
- 积极改进目标：X × 0.85 km（改进15%）
```

