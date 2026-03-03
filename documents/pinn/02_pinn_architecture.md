---
title: PINN 技术方案：浅水方程潮流重建
version: 1.0
created: 2026-02-27
---

# PINN 技术方案：浅水方程约束的潮流场重建

## 1. 物理模型：浅水方程（SWE）

### 1.1 为什么用浅水方程

| 对比项 | 旧方案（N-S）| 新方案（SWE）|
|-------|------------|------------|
| 适用对象 | 通用流体（Re任意）| **近海潮流**（精确适用）|
| Re 假设 | 硬编码 Re=100（严重错误）| **无需 Re，直接建模重力波**|
| 是否含科里奥利力 | 否 | ✅ 明确包含（海洋必须考虑）|
| 计算代价 | 需要二阶导（昂贵）| 仅需一阶导（适合在线更新）|
| 潮流适用性 | ❌ 不适合 | ✅ 标准潮流动力学方程 |

### 1.2 线性化浅水方程（适合潮流建模的简化形式）

$$\frac{\partial u}{\partial t} - fv = -g\frac{\partial \eta}{\partial x} + F_x$$

$$\frac{\partial v}{\partial t} + fu = -g\frac{\partial \eta}{\partial y} + F_y$$

$$\frac{\partial \eta}{\partial t} + \frac{\partial (Hu)}{\partial x} + \frac{\partial (Hv)}{\partial y} = 0$$

符号说明：
- `u, v`：x（东向）和 y（北向）方向流速分量
- `η`：水面高程（潮位）
- `H`：静止水深（已知，来自海图）
- `f = 2Ω sin(φ)`：科里奥利参数（φ 为纬度）
- `g = 9.81 m/s²`：重力加速度
- `Fx, Fy`：外力项（通常小，可忽略或简化）

### 1.3 潮流分解（融入网络输出设计）

潮流可以分解为主分潮叠加形式，利用此先验知识设计网络输出：

$$u(x, y, t) = \sum_k [U_k(x,y)\cos(\omega_k t) + \hat{U}_k(x,y)\sin(\omega_k t)]$$

其中 $\omega_k$ 为各分潮频率（M2: 0.5059 rad/h, S2: 0.5236 rad/h, K1: 0.2625 rad/h 等）。

---

## 2. PINN 网络架构设计

### 2.1 网络结构

```
输入层: (x, y, t) → 3维

选项A（通用近似）:
  ↓ 傅里叶时间特征编码（编码已知潮流频率分量）
  ↓ 全连接层 × 4（128 神经元，Tanh 激活）
  ↓ 残差连接
输出层: (u, v, η) → 3维（流速 + 水位） 

选项B（物理分解）:
  ↓ 对每个主分潮 k，预测 (U_k, V_k, Û_k, V̂_k)
  ↓ 合并输出: u = Σ [U_k cos(ω_k t) + Û_k sin(ω_k t)]
```

**推荐选项 A**：简单有效，更灵活。傅里叶编码帮助网络学习时间周期性。

### 2.2 傅里叶时间特征编码

将时间坐标编码为已知潮流频率的三角函数：

```python
# 主要分潮频率（rad/hour）
TIDAL_FREQUENCIES = {
    'M2': 0.5059,   # 主要半日潮，最重要
    'S2': 0.5236,   # 太阳半日潮
    'N2': 0.4964,   # 大椭圆半日潮
    'K1': 0.2625,   # 太阳-月球合成全日潮
    'O1': 0.2432,   # 主要全日潮
}

def tidal_time_encoding(t_hours, frequencies):
    """将时间编码为分潮正余弦特征"""
    features = []
    for freq in frequencies.values():
        features.append(torch.cos(freq * t_hours))
        features.append(torch.sin(freq * t_hours))
    return torch.stack(features, dim=-1)  # (N, 2*n_freq)
```

---

## 3. 损失函数设计

### 3.1 复合损失

$$\mathcal{L}_{total} = \alpha_{swe} \mathcal{L}_{SWE} + \alpha_{data} \mathcal{L}_{data} + \alpha_{bc} \mathcal{L}_{BC} + \alpha_{ic} \mathcal{L}_{IC}$$

### 3.2 各损失项定义

**SWE 残差损失**（核心物理约束，无监督）：

$$\mathcal{L}_{SWE} = \left\|\frac{\partial u}{\partial t} - fv + g\frac{\partial \eta}{\partial x}\right\|^2 + \left\|\frac{\partial v}{\partial t} + fu + g\frac{\partial \eta}{\partial y}\right\|^2 + \left\|\frac{\partial \eta}{\partial t} + \frac{\partial (Hu)}{\partial x} + \frac{\partial (Hv)}{\partial y}\right\|^2$$

在随机采样的配置点（无测量数据）处计算。

**数据拟合损失**（稀疏测量监督）：

$$\mathcal{L}_{data} = \frac{1}{N_{obs}}\sum_{i=1}^{N_{obs}} \left[(u_{pred,i} - u_{meas,i})^2 + (v_{pred,i} - v_{meas,i})^2\right]$$

仅在浮标位置和 AUV 历史轨迹点处计算。

**边界条件损失**（海岸线法向流速 = 0）：

$$\mathcal{L}_{BC} = \|u_n|_{boundary}\|^2$$

**权重设置**：

```python
loss_weights = {
    'swe':  1.0,   # 物理约束（无数据时的主要约束）
    'data': 10.0,  # 数据拟合（稀疏但精确，权重高）
    'bc':   5.0,   # 边界条件
    'ic':   1.0,   # 初始条件（若有历史数据则启用）
}
```

---

## 4. 训练流程

### 4.1 离线预训练

```
目的: 学习该海域典型的潮流时空模式
数据: 历史浮标数据（数周~数月）
训练方式:
  1. 在时空域中随机采样配置点 → 计算 L_SWE
  2. 在浮标位置采样 → 计算 L_data
  3. Adam + L-BFGS 联合优化
输出: 预训练权重（捕捉了该海峡潮流的物理规律）
```

### 4.2 在线数据同化（任务中实时更新）

```
目的: 利用 AUV 实时测量更新流场预测
触发条件: 每隔 Δt（如 5 分钟）更新一次
步骤:
  1. 收集 AUV DVL 当前位置流速测量（1个新数据点）
  2. 将新点加入稀疏数据集
  3. 用小学习率微调整个网络（或仅最后几层）
  4. 更新未来 T 时间内的流场预测
  5. 通知 DRL 规划器重规划
```

### 4.3 仿真研究中的实现（如何合理操作）

```
仿真"地面真实":
  用简化的解析潮流模型生成完整时空流场
  （例如：M2 + S2 分潮叠加，参数化的水深地形）

给 PINN 的输入（严格限制！）:
  ✅ 3~8 个固定浮标位置的时间序列
  ✅ AUV 已走过轨迹上的 DVL 测量（含噪声）
  ❌ 禁止访问其他位置的完整流场

评估时:
  用仿真"地面真实"全域流场 vs PINN 预测 → 计算 MAE/RMSE
  （评估时才访问完整流场，不参与训练）
```

---

## 5. 数据注入方式（稀疏程度设计）

### 5.1 浮标配置方案

| 方案 | 浮标数量 | 覆盖模式 | 信息量 | 适用场景 |
|------|---------|---------|-------|---------|
| 极稀疏 | 3 个 | 海峡两端 + 中间 | 很少 | 渐进实验 |
| **标准（推荐）** | **5~6 个** | **均匀分布** | **中等** | **主实验** |
| 密集 | 8~10 个 | 网格覆盖 | 较多 | 上限分析 |

### 5.2 噪声模型

```python
# DVL 测量噪声模型
dvl_noise_std = 0.02  # m/s（典型 DVL 精度）

# 浮标测量噪声（通常比 DVL 更精确，但受波浪干扰）
buoy_noise_std = 0.05  # m/s

measured_u = true_u + np.random.normal(0, dvl_noise_std)
measured_v = true_v + np.random.normal(0, dvl_noise_std)
```

---

## 6. 对比旧 PINN 方案的技术改进总结

| 技术点 | 旧方案 | 新方案 |
|-------|-------|-------|
| 物理方程 | N-S（Re=100，不适合洋流）| **SWE（精确适合潮流）**|
| 输入数据 | 仿真全域采样（循环论证）| **稀疏浮标 + DVL**|
| 时间编码 | 原始 t 坐标 | **分潮傅里叶编码**（利用先验知识）|
| 在线更新 | 仅最后一层 | **全网络小步更新**（保持物理约束）|
| 验证方式 | 用同一仿真器验证（无意义）| **独立测试集，仿真真值仅用于评估**|
| 推理开销 | 每步 autograd（慢）| **预计算流场网格，DRL 查表**（快）|

---

## 7. 实现细节（代码对应）

### 7.1 核心文件

| 文件 | 作用 |
|------|------|
| `gym_ocean/pinn/models/tidal_pinn.py` | TidalPINN 网络（分潮傅里叶时间编码）|
| `gym_ocean/pinn/models/swe_losses.py` | SWE 复合损失函数 |
| `gym_ocean/pinn/data/tidal_generator.py` | 潮流仿真数据生成器 |
| `gym_ocean/pinn/data/sparse_sampler.py` | 稀疏浮标采样器 |
| `gym_ocean/pinn/training/tidal_trainer.py` | 两阶段训练器 |
| `gym_ocean/pinn/tidal_predictor.py` | 推理接口 |

### 7.2 量纲处理说明（关键！）

网络坐标均已归一化（`x_norm = x_real / x_scale`），autograd 得到的是归一化坐标的导数。
SWE 损失全部在**归一化坐标系**计算，物理常数相应缩放：

```python
# 将 SWE 方程乘以 t_unit/U_scale 进行无量纲化
f_scaled   = f × t_unit          # 科里奥利参数（无量纲）
g_over_x   = g × t_unit / x_scale # 重力项（无量纲）
H_scaled   = H × t_unit / x_scale # 连续方程水深项（无量纲）
```

### 7.3 训练建议配置

```bash
# 标准实验（2000 Adam + 300 L-BFGS，CPU 测试约 2 分钟）
conda run -n auv-sb3 python pinn/train_tidal_pinn.py \
    --n_epochs_adam 2000 --n_epochs_lbfgs 300 \
    --save_path pinn/checkpoints/tidal_pinn

# 精度评估（含三个基线对比）
conda run -n auv-sb3 python pinn/evaluate_pinn.py \
    --model pinn/checkpoints/tidal_pinn_lbfgs.pt
```
