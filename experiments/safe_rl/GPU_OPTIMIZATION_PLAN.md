# GPU 利用率优化方案

**日期**: 2025-12-01
**目标**: 将单进程 GPU 利用率从 5-10% 提升到 50%+

---

## 一、问题诊断

### 当前瓶颈分析

| 阶段 | 耗时占比 | 瓶颈位置 | GPU状态 |
|------|----------|----------|---------|
| 数据收集 | ~80% | CPU (环境仿真) | 空闲 |
| 策略更新 | ~20% | CPU→GPU 传输 | 10% 利用率 |

### 根本原因

1. **单环境串行采样**: 每次只采集 1 个 transition
2. **小 Batch Size**: 64 太小，无法填满 GPU
3. **频繁数据传输**: 每个 mini-batch 都要 CPU→GPU
4. **网络规模小**: 计算量不足以充分利用 GPU

---

## 二、优化方案

### 方案 A: 向量化环境 (推荐，收益最大)

**原理**: 同时运行多个环境实例，批量采样

```python
# 当前: 单环境
env = AUVEnv()
obs = env.reset()
action = agent.predict(obs)  # shape: (act_dim,)
next_obs, reward, ... = env.step(action)

# 优化后: 向量化环境
from stable_baselines3.common.vec_env import SubprocVecEnv
env = SubprocVecEnv([lambda: AUVEnv() for _ in range(n_envs)])
obs = env.reset()  # shape: (n_envs, obs_dim)
actions = agent.predict(obs)  # shape: (n_envs, act_dim) - 批量推理
next_obs, rewards, ... = env.step(actions)  # 并行执行
```

**预期收益**:
- n_envs=8 时，数据收集速度提升 4-6x
- GPU 推理批量化，利用率提升 20-30%

**实现难度**: ⭐⭐⭐ (中等，需要修改 train.py 和 buffer)

---

### 方案 B: 增大 Batch Size

**原理**: 更大的 batch 能更好地利用 GPU 并行能力

```yaml
# 当前配置
batch_size: 64
n_steps: 2048

# 优化配置
batch_size: 512  # 或 1024
n_steps: 4096    # 增大以保持更新频率
```

**预期收益**:
- GPU 计算密度提升 3-5x
- 训练更稳定 (更准确的梯度估计)

**实现难度**: ⭐ (简单，只需修改配置)

**注意事项**:
- 显存占用增加，但 RTX 2080 Ti 11GB 足够
- 可能需要调整学习率 (线性缩放)

---

### 方案 C: Buffer 存储优化

**原理**: 避免频繁的 CPU→GPU 数据传输

```python
# 当前: 存储在 CPU numpy
self.observations = np.zeros((buffer_size, obs_dim), dtype=np.float32)

# 优化后: 直接存储在 GPU
self.observations = torch.zeros((buffer_size, obs_dim), device=device)

# 或使用 pinned memory 加速传输
self.observations = torch.zeros((buffer_size, obs_dim)).pin_memory()
```

**预期收益**:
- 减少 30-50% 的数据传输开销
- 与方案 B 配合效果更好

**实现难度**: ⭐⭐ (较简单)

---

### 方案 D: 增大网络规模

**原理**: 更大的网络 = 更多 GPU 计算

```yaml
# 当前配置
hidden_dims: [256, 256]

# 优化配置
hidden_dims: [512, 512]
# 或
hidden_dims: [256, 256, 256]
```

**预期收益**:
- 计算量增加 2-4x
- 可能提升模型表达能力

**实现难度**: ⭐ (简单，修改配置)

**注意事项**:
- 可能需要更多训练步数
- 对当前任务可能过拟合

---

### 方案 E: 异步数据收集 (高级)

**原理**: 数据收集和策略更新并行执行

```
┌──────────────┐     ┌──────────────┐
│  Worker 1    │     │   Learner    │
│  (CPU)       │────>│   (GPU)      │
│  采样环境    │     │   更新策略   │
└──────────────┘     └──────────────┘
       │                    │
       └────── 共享内存 ─────┘
```

**预期收益**:
- 理论上可达 100% GPU 利用率
- 训练吞吐量提升 2-3x

**实现难度**: ⭐⭐⭐⭐⭐ (复杂，需要重构)

---

## 三、推荐实施顺序

### 阶段 1: 快速优化 (30分钟)
- [x] 并行运行多个实验 (已完成)
- [ ] **方案 B**: 增大 batch_size 到 512
- [ ] **方案 D**: 网络改为 [512, 512]

### 阶段 2: 中等优化 (2-3小时)
- [ ] **方案 A**: 实现向量化环境 (n_envs=4)
- [ ] **方案 C**: Buffer 使用 pinned memory

### 阶段 3: 深度优化 (可选)
- [ ] **方案 E**: 异步训练架构

---

## 四、配置对比

| 配置项 | 当前值 | 阶段1 | 阶段2 |
|--------|--------|-------|-------|
| batch_size | 64 | 512 | 512 |
| n_steps | 2048 | 4096 | 2048 |
| hidden_dims | [256,256] | [512,512] | [512,512] |
| n_envs | 1 | 1 | 4 |
| buffer存储 | CPU numpy | CPU numpy | pinned memory |
| **预期GPU利用率** | 5-10% | 20-30% | 50-70% |

---

## 五、代码修改清单

### 阶段 1 修改文件:
1. `configs/exp2_cost_limit/*.yaml` - 修改 batch_size, hidden_dims
2. 无需修改 Python 代码

### 阶段 2 修改文件:
1. `train.py` - 添加向量化环境支持
2. `algorithms/buffer.py` - 支持批量添加、pinned memory
3. `algorithms/ppo_lagrangian.py` - predict 支持批量输入

---

## 六、风险评估

| 优化项 | 风险 | 缓解措施 |
|--------|------|----------|
| 增大 batch_size | 训练不稳定 | 线性缩放学习率 |
| 向量化环境 | 内存占用增加 | 监控内存使用 |
| 增大网络 | 过拟合 | 添加 dropout/正则化 |

---

## 七、验证指标

优化后需要验证:
1. GPU 利用率 (nvidia-smi)
2. 训练 FPS (frames per second)
3. 最终性能 (reward, cost, success_rate)
4. 训练稳定性 (loss 曲线)

---

**下一步**: 确认方案后开始实施阶段 1 优化
