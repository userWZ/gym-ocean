---
title: PINN AUV 实施指南（历史参考与当前主线说明）
version: 1.1.0
created: 2026-03-01
updated: 2026-04-08
author: Codex
status: review
---

# 基于PINN的AUV洋流重建实施指南

> 说明：本文档保留为历史实施参考。当前主线已切换到 SWE-PINN + Time-Expanded A*，与 N-S / 3D 涡旋相关的内容仅供对照，不作为第一阶段实现目标。

## 当前主线先看这里

### 当前方案

- 感知端：`SWE-PINN` 重建二维深度平均潮流场
- 规划端：`Time-Expanded A*`
- 第一阶段数据：解析潮流场生成的稀疏浮标观测
- 第一阶段目标：先跑通 `Pure NN` vs `SWE-PINN`，再接最小规划闭环

### 当前仓库现实

- `algorithms/swe_pinn/` 下已有训练、评估与对比入口脚本
- 当前目录已完成可维护源码重构，不再依赖缺失的 `gym_ocean.pinn` 源码
- 但当前仍是“部分闭环”：
  - 已有 `SWE-PINN` 训练/推理/公平评估链路
  - 已有 `Baseline-Straight`、`Oracle + A*` 和 `mock PINN + A*`
  - 尚未补齐 `Harmonic`、`GP/Kriging`、`Pure NN`、真实 `SWE-PINN + A*`、`DVL-Reactive`

### 第一阶段推荐执行顺序

1. 用 `algorithms/swe_pinn/train_tidal_pinn.py` 和 `evaluate_pinn.py` 固化当前结果
2. 在解析潮流场上补 `Pure NN` 与 `SWE-PINN`
3. 补 `Harmonic Fitting` 与 `GP/Kriging`
4. 将真实 `TidalPredictor` 接入 `TimeExpandedAStar`
5. 再补 `DVL-Reactive` 与边界/傅里叶消融

### 本文档剩余部分如何使用

- 下文涉及 `CMEMS`、`ADCP`、`HF 雷达`、`3D 流场`、`N-S` 的内容，主要作为第二阶段后续扩展或历史参考
- 若与 `02_pinn_architecture.md`、`03_experiment_design.md`、`08_execution_roadmap.md` 冲突，以后三者为准

## 一、问题定义与数据源

### 1.1 应用场景
- **目标**：利用 PINN 重建 AUV 所处海峡的深度平均潮流场，并为上层规划提供时空预报
- **核心思想**：结合物理方程约束 + 可用观测数据，让神经网络学会预测任意时空点的流速和潮位

### 1.2 推荐数据源

#### 全球或区域规模（粗分辨率，低成本）
1. **Copernicus Marine Service (CMEMS)** ⭐ 最推荐
   - 网址：https://marine.copernicus.eu/ 或 https://data.marine.copernicus.eu/
   - 分辨率：0.08°（约8 km）或 1/12°（约9 km）
   - 时间：日均、小时均等多个时间分辨率
   - 覆盖：全球或特定海域
   - 数据类型：3D流速场（u,v,w）、温度、盐度等
   - 访问方式：Python cdsapi 客户端，直接下载 NetCDF 格式
   - 成本：**免费**（需注册）
   
   **下载示例**：
   ```python
   import cdsapi
   client = cdsapi.Client()
   
   # 下载全球海洋分析预报产品
   client.retrieve(
       'global-analysisforecast-phy-001-024',
       {
           'date': '2025-01-15',
           'time': '12:00',
           'variable': 'eastward_sea_water_velocity',  # u分量
           'latitude': [30, 50],  # 维度范围
           'longitude': [100, 130],  # 经度范围
           'depth': [0, 100, 500],  # 深度(米)
       },
       'ocean_current.nc'
   )
   ```

2. **NOAA 全球海表流（OSCAR）**
   - 网址：https://www.pmel.noaa.gov/global-tropical-moored-buoy-array/pmel/tao/
   - 分辨率：1/6°（约18.5 km）
   - 时间分辨率：5天、月均、季均
   - 覆盖：70°S-70°N，全球范围
   - 数据类型：海表流速
   - 成本：**免费**
   
3. **Mercator Océan 全球预报系统**
   - 分辨率：1/12°（约9 km）
   - 特点：包含每小时平均数据，支持未来10天预报
   - 成本：**免费**（通过CMEMS）

#### 强潮流/湍流区域（高分辨率，高成本但可获取）
1. **HF雷达实时观测网**
   - 涵盖美国、加拿大、欧洲等沿岸区域
   - 分辨率：1-5 km，更新频率高（小时级）
   - 网址：https://www.ncei.noaa.gov/products/nearshore-nowcast-analysis-surface-currents
   - 成本：**免费**
   - 特点：实时性好，但仅限表层

2. **声学多普勒流速仪（ADCP）数据**
   - 沿船测量或浮标固定安装
   - 垂直分辨率：1-10米
   - 时间分辨率：可配置（秒到分钟级）
   - 成本：需购买和部署设备（$10k-$100k+）
   - 数据访问：全球海洋流数据库（GOCD）
   - 网址：https://www.ncei.noaa.gov/products/global-ocean-currents-database

3. **北海潮流与涡旋数据（案例）**
   - 地点：北海Skagerrak、西通道等强潮流区
   - 数据源：Lagrangian漂流浮标观测
   - 参考：Essd.copernicus.org 上的"North Sea Lagrangian drifter observations"论文
   - 特点：已有高分辨率处理好的数据集

4. **研究机构流域观测数据**
   - Woods Hole海洋研究所、SCRIPPS等
   - 通过论文附加数据或开放数据库获取
   - 通常包含精细流速分布

### 1.3 强洋流/湍流场景推荐位置
| 地点 | 特征 | 推荐数据源 |
|------|------|----------|
| **西通道（English Channel West）** | 强M2潮流（60+ cm/s），复杂地形 | CMEMS, HF radar, ADCP |
| **Skagerrak（北欧）** | 多股洋流交汇，非线性现象 | CMEMS, HF radar, 北海数据集 |
| **湾流（Gulf Stream）** | 强西边界流，高速涡旋 | CMEMS, 涡旋跟踪数据 |
| **黑潮** | 西太平洋强流，高变率 | CMEMS, 日本地球观测网 |
| **海峡与管道** | 高速喷流（例如Strait of Gibraltar） | CMEMS, 现场测量数据 |

---

## 二、实施步骤

### 步骤1：数据获取与预处理

#### 1.1 从CMEMS下载数据
```python
import cdsapi
import xarray as xr
import numpy as np

# 初始化CMEMS客户端
client = cdsapi.Client()

# 定义下载参数（以全球海洋分析预报为例）
request = {
    'product': 'global-analysisforecast-phy-001-024',  # 1/12°分辨率分析预报
    'date': ['2024-06-01', '2024-06-30'],  # 查询日期范围
    'time': ['00:00', '06:00', '12:00', '18:00'],      # 每日4个时刻
    'variable': [
        'eastward_sea_water_velocity',   # u分量 (m/s)
        'northward_sea_water_velocity',  # v分量 (m/s)
        'sea_water_velocity_vertical',   # w分量 (m/s)
    ],
    'depth': np.linspace(0, 500, 20).tolist(),  # 0-500m深度采样20层
    'latitude': [-80, 80],      # 全球覆盖
    'longitude': [-180, 180],
    'format': 'netcdf',
}

# 下载
client.retrieve(request['product'], request, 'cmems_data.nc')

# 加载与预处理
ds = xr.open_dataset('cmems_data.nc')
print(ds)  # 查看数据结构

# 提取感兴趣区域（例如某个AUV活动水域，如10x10度）
subset = ds.sel(
    latitude=slice(30, 40),    # 纬度范围
    longitude=slice(120, 130), # 经度范围
    depth=slice(0, 100)        # 深度范围
)

# 时间和空间内插（可选，提升数据密度）
subset_interp = subset.interp(
    longitude=np.linspace(120, 130, 200),  # 经度200个点
    latitude=np.linspace(30, 40, 200),     # 纬度200个点
    depth=np.linspace(0, 100, 50),         # 深度50层
    time=np.linspace(subset.time.values[0], subset.time.values[-1], 1000)  # 时间1000个点
)

subset_interp.to_netcdf('preprocessed_flow.nc')
```

#### 1.2 从ADCP/HF雷达等观测融合
```python
# 如果有现场ADCP观测，将其作为"hard constraint"（边界/初值条件）
# 或"soft constraint"（数据损失项）

import pandas as pd

# 假设你有ADCP点观测数据
adcp_data = pd.read_csv('adcp_observations.csv')
# 列：time, lat, lon, depth, u, v, w

# 转换为张量格式用于PINN训练
adcp_points = {
    'coords': np.column_stack([adcp_data['lon'], adcp_data['lat'], 
                                adcp_data['depth'], adcp_data['time']]),
    'values': np.column_stack([adcp_data['u'], adcp_data['v'], 
                               adcp_data['w']])
}
```

### 步骤2：PINN网络设计

#### 2.1 基础架构（PyTorch）
```python
import torch
import torch.nn as nn
import torch.optim as optim

class FlowFieldPINN(nn.Module):
    """物理信息神经网络 - 用于3D不可压流场重建"""
    
    def __init__(self, input_dim=4, hidden_dim=256, num_layers=5):
        super(FlowFieldPINN, self).__init__()
        
        # 输入维度：4 (x, y, z, t)
        # 输出维度：4 (u, v, w, p) - 速度三分量 + 压力
        
        layers = []
        layers.append(nn.Linear(input_dim, hidden_dim))
        layers.append(nn.Tanh())
        
        for _ in range(num_layers - 2):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.Tanh())
        
        layers.append(nn.Linear(hidden_dim, 4))  # 输出：u, v, w, p
        
        self.net = nn.Sequential(*layers)
        
    def forward(self, x, y, z, t):
        """
        输入：张量形状 (N,)
        输出：张量形状 (N, 4) = [u, v, w, p]
        """
        # 拼接输入
        inputs = torch.stack([x, y, z, t], dim=1)  # (N, 4)
        
        output = self.net(inputs)  # (N, 4)
        u, v, w, p = output[:, 0], output[:, 1], output[:, 2], output[:, 3]
        
        return u, v, w, p
    
    def compute_derivatives(self, x, y, z, t):
        """计算网络输出对输入的偏导数（用于PDE残差）"""
        
        x.requires_grad_(True)
        y.requires_grad_(True)
        z.requires_grad_(True)
        t.requires_grad_(True)
        
        u, v, w, p = self.forward(x, y, z, t)
        
        # 一阶导数
        u_x = torch.autograd.grad(u.sum(), x, create_graph=True)[0]
        u_y = torch.autograd.grad(u.sum(), y, create_graph=True)[0]
        u_z = torch.autograd.grad(u.sum(), z, create_graph=True)[0]
        u_t = torch.autograd.grad(u.sum(), t, create_graph=True)[0]
        
        v_x = torch.autograd.grad(v.sum(), x, create_graph=True)[0]
        v_y = torch.autograd.grad(v.sum(), y, create_graph=True)[0]
        v_z = torch.autograd.grad(v.sum(), z, create_graph=True)[0]
        v_t = torch.autograd.grad(v.sum(), t, create_graph=True)[0]
        
        w_x = torch.autograd.grad(w.sum(), x, create_graph=True)[0]
        w_y = torch.autograd.grad(w.sum(), y, create_graph=True)[0]
        w_z = torch.autograd.grad(w.sum(), z, create_graph=True)[0]
        w_t = torch.autograd.grad(w.sum(), t, create_graph=True)[0]
        
        p_x = torch.autograd.grad(p.sum(), x, create_graph=True)[0]
        p_y = torch.autograd.grad(p.sum(), y, create_graph=True)[0]
        p_z = torch.autograd.grad(p.sum(), z, create_graph=True)[0]
        
        # 二阶导数（Laplacian）
        u_xx = torch.autograd.grad(u_x.sum(), x, create_graph=True)[0]
        u_yy = torch.autograd.grad(u_y.sum(), y, create_graph=True)[0]
        u_zz = torch.autograd.grad(u_z.sum(), z, create_graph=True)[0]
        
        v_xx = torch.autograd.grad(v_x.sum(), x, create_graph=True)[0]
        v_yy = torch.autograd.grad(v_y.sum(), y, create_graph=True)[0]
        v_zz = torch.autograd.grad(v_z.sum(), z, create_graph=True)[0]
        
        w_xx = torch.autograd.grad(w_x.sum(), x, create_graph=True)[0]
        w_yy = torch.autograd.grad(w_y.sum(), y, create_graph=True)[0]
        w_zz = torch.autograd.grad(w_z.sum(), z, create_graph=True)[0]
        
        return {
            'u': u, 'v': v, 'w': w, 'p': p,
            'u_t': u_t, 'v_t': v_t, 'w_t': w_t,
            'u_x': u_x, 'u_y': u_y, 'u_z': u_z,
            'v_x': v_x, 'v_y': v_y, 'v_z': v_z,
            'w_x': w_x, 'w_y': w_y, 'w_z': w_z,
            'p_x': p_x, 'p_y': p_y, 'p_z': p_z,
            'u_xx': u_xx, 'u_yy': u_yy, 'u_zz': u_zz,
            'v_xx': v_xx, 'v_yy': v_yy, 'v_zz': v_zz,
            'w_xx': w_xx, 'w_yy': w_yy, 'w_zz': w_zz,
        }
```

### 步骤3：损失函数设计

#### 3.1 四项损失的合成
```python
def compute_loss(model, batch_pde, batch_data, batch_bc, device):
    """
    计算总损失 = α1*L_pde + α2*L_continuity + α3*L_bc + α4*L_data
    
    参数：
    - batch_pde: PDE采样点 {'x', 'y', 'z', 't'} (N_pde, 1)
    - batch_data: 观测数据点 {'x', 'y', 'z', 't', 'u', 'v', 'w'} (N_data, 7)
    - batch_bc: 边界点 {'x', 'y', 'z', 't', 'u_bc', 'v_bc', 'w_bc'} (N_bc, 7)
    """
    
    Re = 100.0  # Reynolds数（无量纲化参数）
    
    # ========== 1. PDE损失：Navier-Stokes方程残差 ==========
    x_pde = batch_pde['x'].to(device).requires_grad_(True)
    y_pde = batch_pde['y'].to(device).requires_grad_(True)
    z_pde = batch_pde['z'].to(device).requires_grad_(True)
    t_pde = batch_pde['t'].to(device).requires_grad_(True)
    
    derivs = model.compute_derivatives(x_pde, y_pde, z_pde, t_pde)
    
    u = derivs['u']
    v = derivs['v']
    w = derivs['w']
    p = derivs['p']
    
    # Navier-Stokes动量方程（x方向）
    navier_stokes_x = (
        derivs['u_t'] + 
        u * derivs['u_x'] + v * derivs['u_y'] + w * derivs['u_z'] +
        derivs['p_x'] - 
        (1.0 / Re) * (derivs['u_xx'] + derivs['u_yy'] + derivs['u_zz'])
    )
    
    # Navier-Stokes动量方程（y方向）
    navier_stokes_y = (
        derivs['v_t'] + 
        u * derivs['v_x'] + v * derivs['v_y'] + w * derivs['v_z'] +
        derivs['p_y'] - 
        (1.0 / Re) * (derivs['v_xx'] + derivs['v_yy'] + derivs['v_zz'])
    )
    
    # Navier-Stokes动量方程（z方向）
    navier_stokes_z = (
        derivs['w_t'] + 
        u * derivs['w_x'] + v * derivs['w_y'] + w * derivs['w_z'] +
        derivs['p_z'] - 
        (1.0 / Re) * (derivs['w_xx'] + derivs['w_yy'] + derivs['w_zz'])
    )
    
    L_pde = (
        torch.mean(navier_stokes_x ** 2) +
        torch.mean(navier_stokes_y ** 2) +
        torch.mean(navier_stokes_z ** 2)
    )
    
    # ========== 2. 连续性方程损失：∇·u = 0 ==========
    continuity = derivs['u_x'] + derivs['v_y'] + derivs['w_z']
    L_continuity = torch.mean(continuity ** 2)
    
    # ========== 3. 边界条件损失 ==========
    x_bc = batch_bc['x'].to(device)
    y_bc = batch_bc['y'].to(device)
    z_bc = batch_bc['z'].to(device)
    t_bc = batch_bc['t'].to(device)
    u_bc_true = batch_bc['u_bc'].to(device)
    v_bc_true = batch_bc['v_bc'].to(device)
    w_bc_true = batch_bc['w_bc'].to(device)
    
    u_bc_pred, v_bc_pred, w_bc_pred, _ = model.forward(x_bc, y_bc, z_bc, t_bc)
    
    L_bc = (
        torch.mean((u_bc_pred - u_bc_true) ** 2) +
        torch.mean((v_bc_pred - v_bc_true) ** 2) +
        torch.mean((w_bc_pred - w_bc_true) ** 2)
    )
    
    # ========== 4. 数据损失：网络预测 vs 观测 ==========
    x_data = batch_data['x'].to(device)
    y_data = batch_data['y'].to(device)
    z_data = batch_data['z'].to(device)
    t_data = batch_data['t'].to(device)
    u_data = batch_data['u'].to(device)
    v_data = batch_data['v'].to(device)
    w_data = batch_data['w'].to(device)
    
    u_pred, v_pred, w_pred, _ = model.forward(x_data, y_data, z_data, t_data)
    
    L_data = (
        torch.mean((u_pred - u_data) ** 2) +
        torch.mean((v_pred - v_data) ** 2) +
        torch.mean((w_pred - w_data) ** 2)
    )
    
    # ========== 总损失：加权组合 ==========
    alpha1 = 1.0    # Navier-Stokes权重
    alpha2 = 1.0    # 连续性权重
    alpha3 = 10.0   # 边界条件权重（通常更重）
    alpha4 = 10.0   # 数据损失权重（通常更重）
    
    L_total = alpha1 * L_pde + alpha2 * L_continuity + alpha3 * L_bc + alpha4 * L_data
    
    return L_total, {'L_pde': L_pde, 'L_continuity': L_continuity, 
                     'L_bc': L_bc, 'L_data': L_data}
```

### 步骤4：采样点生成

#### 4.1 域内点（PDE残差）、边界点、初值点
```python
def generate_training_points(x_range, y_range, z_range, t_range, n_pde=5000, n_bc=500, n_data=1000):
    """
    生成PINN训练的采样点
    """
    
    # PDE域内采样点（用于优化Navier-Stokes残差）
    x_pde = torch.rand(n_pde, 1) * (x_range[1] - x_range[0]) + x_range[0]
    y_pde = torch.rand(n_pde, 1) * (y_range[1] - y_range[0]) + y_range[0]
    z_pde = torch.rand(n_pde, 1) * (z_range[1] - z_range[0]) + z_range[0]
    t_pde = torch.rand(n_pde, 1) * (t_range[1] - t_range[0]) + t_range[0]
    
    pde_points = {'x': x_pde, 'y': y_pde, 'z': z_pde, 't': t_pde}
    
    # 边界点采样（AUV表面边界条件）
    # 边界1：x=x_min (无穿透、无滑移)
    x_bc1 = torch.full((n_bc//4, 1), x_range[0])
    y_bc1 = torch.rand(n_bc//4, 1) * (y_range[1] - y_range[0]) + y_range[0]
    z_bc1 = torch.rand(n_bc//4, 1) * (z_range[1] - z_range[0]) + z_range[0]
    t_bc1 = torch.rand(n_bc//4, 1) * (t_range[1] - t_range[0]) + t_range[0]
    u_bc1 = torch.zeros(n_bc//4, 1)  # 无滑移边界：u=0
    v_bc1 = torch.zeros(n_bc//4, 1)
    w_bc1 = torch.zeros(n_bc//4, 1)
    
    # 边界2：x=x_max (无穿透、无滑移)
    x_bc2 = torch.full((n_bc//4, 1), x_range[1])
    y_bc2 = torch.rand(n_bc//4, 1) * (y_range[1] - y_range[0]) + y_range[0]
    z_bc2 = torch.rand(n_bc//4, 1) * (z_range[1] - z_range[0]) + z_range[0]
    t_bc2 = torch.rand(n_bc//4, 1) * (t_range[1] - t_range[0]) + t_range[0]
    u_bc2 = torch.zeros(n_bc//4, 1)
    v_bc2 = torch.zeros(n_bc//4, 1)
    w_bc2 = torch.zeros(n_bc//4, 1)
    
    # 远场边界（可选）：给定入射流
    x_bc3 = torch.rand(n_bc//2, 1) * (x_range[1] - x_range[0]) + x_range[0]
    y_bc3 = torch.full((n_bc//2, 1), y_range[1])  # 远场边界y=y_max
    z_bc3 = torch.rand(n_bc//2, 1) * (z_range[1] - z_range[0]) + z_range[0]
    t_bc3 = torch.rand(n_bc//2, 1) * (t_range[1] - t_range[0]) + t_range[0]
    u_bc3 = 0.5 * torch.ones(n_bc//2, 1)  # 远场流速：u = 0.5 m/s
    v_bc3 = torch.zeros(n_bc//2, 1)
    w_bc3 = torch.zeros(n_bc//2, 1)
    
    bc_points = {
        'x': torch.cat([x_bc1, x_bc2, x_bc3]),
        'y': torch.cat([y_bc1, y_bc2, y_bc3]),
        'z': torch.cat([z_bc1, z_bc2, z_bc3]),
        't': torch.cat([t_bc1, t_bc2, t_bc3]),
        'u_bc': torch.cat([u_bc1, u_bc2, u_bc3]),
        'v_bc': torch.cat([v_bc1, v_bc2, v_bc3]),
        'w_bc': torch.cat([w_bc1, w_bc2, w_bc3]),
    }
    
    return pde_points, bc_points
```

### 步骤5：训练流程（Adam + L-BFGS混合优化）

#### 5.1 完整训练函数
```python
def train_pinn(model, data_loader, x_range, y_range, z_range, t_range, 
               n_epochs_adam=1000, n_epochs_lbfgs=100, device='cuda'):
    """
    两阶段训练：Adam预热 + L-BFGS精调
    """
    
    model.to(device)
    
    # ========== 阶段1：Adam优化器（快速降低损失） ==========
    print("=" * 60)
    print("阶段1：Adam优化（1000轮）")
    print("=" * 60)
    
    optimizer_adam = optim.Adam(model.parameters(), lr=0.001)
    
    for epoch in range(n_epochs_adam):
        for batch_pde, batch_data, batch_bc in data_loader:
            # 生成采样点
            pde_points, bc_points = generate_training_points(
                x_range, y_range, z_range, t_range, 
                n_pde=1000, n_bc=200, n_data=500
            )
            
            # 计算损失
            loss_total, loss_dict = compute_loss(model, pde_points, batch_data, bc_points, device)
            
            # 反向传播
            optimizer_adam.zero_grad()
            loss_total.backward()
            optimizer_adam.step()
            
            if epoch % 100 == 0:
                print(f"Epoch {epoch}/{n_epochs_adam} | "
                      f"L_total: {loss_total.item():.4e} | "
                      f"L_pde: {loss_dict['L_pde'].item():.4e} | "
                      f"L_data: {loss_dict['L_data'].item():.4e}")
    
    # ========== 阶段2：L-BFGS优化器（精调收敛） ==========
    print("\n" + "=" * 60)
    print("阶段2：L-BFGS优化（100轮）")
    print("=" * 60)
    
    optimizer_lbfgs = optim.LBFGS(model.parameters(), lr=0.1, max_iter=20)
    
    def closure():
        optimizer_lbfgs.zero_grad()
        pde_points, bc_points = generate_training_points(
            x_range, y_range, z_range, t_range, 
            n_pde=2000, n_bc=400, n_data=1000
        )
        loss_total, _ = compute_loss(model, pde_points, batch_data, bc_points, device)
        loss_total.backward()
        return loss_total
    
    for epoch in range(n_epochs_lbfgs):
        loss = optimizer_lbfgs.step(closure)
        if epoch % 10 == 0:
            print(f"L-BFGS Epoch {epoch}/{n_epochs_lbfgs} | Loss: {loss.item():.4e}")
    
    print("\n训练完成！")
    return model
```

### 步骤6：推理与部署

#### 6.1 实时查询流场
```python
def predict_flow_field(model, x, y, z, t, device='cuda'):
    """
    给定时空坐标，预测流场速度与压力
    
    输入：
    - x, y, z, t: 张量或numpy数组，可以是单点或多点
    
    输出：
    - u, v, w, p: 流场三分量与压力
    """
    
    model.eval()
    
    # 转换为张量
    if isinstance(x, np.ndarray):
        x = torch.from_numpy(x).float().to(device)
    if isinstance(y, np.ndarray):
        y = torch.from_numpy(y).float().to(device)
    if isinstance(z, np.ndarray):
        z = torch.from_numpy(z).float().to(device)
    if isinstance(t, np.ndarray):
        t = torch.from_numpy(t).float().to(device)
    
    with torch.no_grad():
        u, v, w, p = model.forward(x, y, z, t)
    
    return u.cpu().numpy(), v.cpu().numpy(), w.cpu().numpy(), p.cpu().numpy()

# ========== AUV运行时示例 ==========
# AUV传感器报告当前位置与时间
auv_position = np.array([
    [50, 75, 100, 6.5],   # 点1：x=50, y=75, z=100, t=6.5
    [52, 78, 105, 6.6],   # 点2：...
    [55, 80, 110, 6.7],   # 点3：...
])

x = auv_position[:, 0:1]
y = auv_position[:, 1:2]
z = auv_position[:, 2:3]
t = auv_position[:, 3:4]

u, v, w, p = predict_flow_field(model, x, y, z, t)

print(f"位置 (50, 75, 100) 处的流速：u={u[0]:.3f}, v={v[0]:.3f}, w={w[0]:.3f} (m/s)")
print(f"压力：p={p[0]:.3f} (Pa)")
```

---

## 三、关键参数调优建议

### 3.1 网络架构
| 参数 | 推荐值 | 说明 |
|------|-------|------|
| 隐层数 | 5-8 | 太少欠拟合，太多过拟合 |
| 隐层宽度 | 128-512 | 较宽网络更易学习复杂PDE |
| 激活函数 | Tanh / GELU | Tanh对PDE较友好 |
| 输入维度 | 4 | (x,y,z,t) |
| 输出维度 | 4 | (u,v,w,p) |

### 3.2 采样策略
| 点类型 | 推荐数量 | 说明 |
|--------|--------|------|
| PDE域内点 | 5000-10000 | 越多精度越高，计算成本越大 |
| 边界点 | 500-2000 | 影响大，值得多投入 |
| 数据点（观测） | 100-1000 | 依赖可用观测密度 |

### 3.3 损失权重
| 权重 | 推荐初值 | 调整策略 |
|------|----------|---------|
| α₁ (Navier-Stokes) | 1.0 | 如果PDE偏差大，增加 |
| α₂ (连续性) | 1.0 | 通常较稳定 |
| α₃ (边界条件) | 10.0 | 很重要！可增加到100 |
| α₄ (观测数据) | 10.0 | 数据质量好时增加 |

### 3.4 优化器参数
| 参数 | 推荐值 | 说明 |
|------|-------|------|
| Adam学习率 | 0.001-0.01 | 太高易发散，太低收敛慢 |
| L-BFGS max_iter | 20-50 | 内部线性搜索迭代 |
| L-BFGS memory | 50 | 记忆梯度方向数 |

---

## 四、故障排查与优化技巧

### 常见问题

| 问题 | 现象 | 解决方案 |
|------|------|---------|
| **收敛失败** | 损失不下降或发散 | 降低学习率；检查数据标准化；增加Adam预热阶段 |
| **PDE残差过大** | L_pde始终>>1 | 增加α₁；增加PDE采样点；检查边界条件是否冲突 |
| **过拟合观测数据** | L_data很小但L_pde很大 | 减少α₄；增加PDE和边界点权重 |
| **计算超时** | 训练太慢 | 减少采样点数；使用GPU；降低网络宽度 |
| **梯度消失/爆炸** | 网络参数停止更新或激增 | 使用梯度裁剪；降低α₃/α₄；检查输入数据范围 |

### 优化技巧

1. **数据标准化**：将输入(x,y,z,t)和输出(u,v,w,p)归一化到[-1,1]或[0,1]
   ```python
   x_normalized = (x - x_mean) / x_std
   ```

2. **自适应权重**：动态调整损失权重
   ```python
   if loss_dict['L_pde'] > loss_dict['L_data']:
       alpha1 *= 0.9  # 降低PDE权重，让网络更贴近数据
   ```

3. **动态采样**：在高残差区增加采样点
   ```python
   # 计算每个采样点的残差，在高残差区重采样
   residuals = compute_pde_residuals(model, pde_points)
   high_residual_indices = torch.where(residuals > threshold)[0]
   ```

4. **多任务学习**：同时优化多个有关联的流场变量

---

## 五、参考代码库与工具

### 开源PINN框架
- **DeepXDE**（推荐）：https://deepxde.readthedocs.io/
  ```bash
  pip install deepxde
  ```
- **NeuralPDE.jl**（Julia）：https://github.com/SciML/NeuralPDE.jl
- **PhyCONet**：https://github.com/gengxiao91/PhyCONet

### 可视化与诊断
```python
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# 绘制预测流场
fig = plt.figure(figsize=(12, 4))

# 水平切片（z=常数）
ax1 = fig.add_subplot(131)
u_slice = u_pred[:100, :100, 10].detach().cpu().numpy()
ax1.imshow(u_slice, cmap='viridis')
ax1.set_title('u速度 (z=常数)')
ax1.colorbar()

# 竖直切片（y=常数）
ax2 = fig.add_subplot(132)
v_slice = v_pred[:100, 50, :].detach().cpu().numpy()
ax2.imshow(v_slice, cmap='viridis')
ax2.set_title('v速度 (y=常数)')

# 时间序列
ax3 = fig.add_subplot(133)
ax3.plot(loss_history)
ax3.set_xlabel('训练迭代')
ax3.set_ylabel('总损失')
ax3.set_yscale('log')

plt.tight_layout()
plt.savefig('pinn_diagnostics.png')
```

---

## 六、预期效果与验证

### 6.1 定量评估指标
```python
def evaluate_pinn(model, test_data, device='cuda'):
    """评估PINN模型性能"""
    
    x_test, y_test, z_test, t_test = test_data['coords']
    u_true, v_true, w_true, p_true = test_data['values']
    
    u_pred, v_pred, w_pred, p_pred = predict_flow_field(
        model, x_test, y_test, z_test, t_test, device
    )
    
    # 相对L2误差
    error_u = np.linalg.norm(u_pred - u_true) / np.linalg.norm(u_true)
    error_v = np.linalg.norm(v_pred - v_true) / np.linalg.norm(v_true)
    error_w = np.linalg.norm(w_pred - w_true) / np.linalg.norm(w_true)
    
    # 平均绝对误差（MAE）
    mae_u = np.mean(np.abs(u_pred - u_true))
    mae_v = np.mean(np.abs(v_pred - v_true))
    mae_w = np.mean(np.abs(w_pred - w_true))
    
    print(f"相对L2误差: u={error_u:.2%}, v={error_v:.2%}, w={error_w:.2%}")
    print(f"平均绝对误差: u={mae_u:.4f}, v={mae_v:.4f}, w={mae_w:.4f}")
    
    return {'rel_error': [error_u, error_v, error_w],
            'mae': [mae_u, mae_v, mae_w]}
```

### 6.2 成功指标
- **PDE残差** < 0.01（或相对于流速梯度）
- **观测拟合误差** < 5-10%（依赖数据噪声）
- **推理时间** < 1ms/点（可实时部署在AUV）

---

## 总结

| 阶段 | 工作内容 | 关键资源 |
|------|---------|----------|
| 数据准备 | 从CMEMS/NOAA获取或融合观测 | CMEMS（免费）、ADCP（付费） |
| 网络设计 | PyTorch实现PINN架构 | DeepXDE或自定义 |
| 训练 | Adam + L-BFGS两阶段优化 | GPU（推荐） |
| 验证 | 与CFD或实测对比 | ANSYS Fluent / 现场数据 |
| 部署 | 嵌入AUV控制系统 | 计算资源受限 → 蒸馏/量化 |

祝你成功构建AUV的洋流感知系统！
