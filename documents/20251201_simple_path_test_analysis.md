# 简单路径跟踪测试分析报告

**日期**: 2024-12-01
**测试目标**: 验证环境是否正确，PPO 是否可以训练得到可用的 agent

## 测试结果

### 1. 环境运行情况
- ✅ 环境可以正常初始化
- ✅ 环境可以正常 reset 和 step
- ❌ 训练 50k 步后 PPO 没有学到有效策略
- ❌ 成功率 0%

### 2. 发现的核心问题

#### 问题 1: Progress 计算错误

**现象**: Progress 从第 2 步开始跳到 40 并保持不变

**原因**:
1. AUV 从 waypoint 0 位置 [0, 0, -10] 开始
2. 初始位置在 acceptance_radius (5m) 内，所以立即被认为到达了 waypoint 0
3. `WaypointManager.current_waypoint_index` 变成 1
4. `QPMI.get_closest_u(position, wp_idx=1)` 搜索范围是 [us[1]-10, us[2]+10] = [40, 110]
5. 即使 AUV 在起点 [0, 0, -10]，返回的 u 也是边界值 40

**代码位置**:
- `gym_ocean/utils/QPMI.py:192-197` - `get_closest_u` 方法
- `gym_ocean/navigation/waypoint_manager.py:76-79` - 初始 waypoint 判定

#### 问题 2: AUV 动力学不稳定

**现象**: 只给恒定前向推力，AUV 开始翻转、俯仰角飙升到 84° 甚至翻转

**原因**:
1. AUV 有 7N 正浮力 (buoyancy 306N > weight 299N)，会缓慢上浮
2. 动力学有强耦合项：
   - `M_uw = 24.0`: 俯仰力矩与 u*w 耦合
   - `N_uv = -24.0`: 偏航力矩与 u*v 耦合
3. 任何小扰动会被放大：
   - 轻微侧向速度 v → 产生偏航力矩 → 更多 v → 正反馈 → 失控
4. 没有自然的恢复力矩使 AUV 回到水平

**代码位置**:
- `gym_ocean/vehicles/auv/auv_config.py:22-64` - AUV 物理参数
- `gym_ocean/vehicles/auv/auv_dynamics.py:104-108` - 耦合力矩计算

#### 问题 3: Reward 设计问题

**现象**: 大部分 reward 是负的

**原因**:
1. 只使用了 `tracking` reward，包含 cross-track error, heading error, pitch error
2. 由于 AUV 动力学不稳定，heading/pitch error 很快变大
3. Progress reward 被 progress 计算 bug 破坏

## 建议修复方案

### 短期 (快速验证环境):

1. **修复 progress 计算**:
   ```python
   # QPMI.get_closest_u 应该从整个路径搜索，或者正确处理起始 waypoint
   def get_closest_u(self, position, wp_idx=None):
       x1 = 0  # 从起点开始搜索
       x2 = self.length
       ...
   ```

2. **简化 AUV 动力学** (仅用于测试):
   - 减小耦合项 `M_uw`, `N_uv`
   - 增加阻尼 `M_q`, `N_r`
   - 或使用简化的运动学模型而非完整动力学

3. **改进初始化**:
   - 初始位置应该在第一个 waypoint 前方，而不是正好在 waypoint 上

### 中期 (正确训练):

1. **使用完整的 action space**:
   - PPO 需要学会控制 thrust, rudder, elevator 来稳定 AUV
   - 增加 reward shaping 来引导学习稳定控制

2. **增加 reward 组件**:
   - 姿态稳定 reward (鼓励保持水平)
   - 速度平滑 reward

3. **Curriculum learning**:
   - 先学习悬停/稳定控制
   - 再学习直线前进
   - 最后学习路径跟踪

## 结论

当前环境存在多个问题导致 PPO 无法有效学习：

1. Progress 计算 bug 破坏了 reward 信号
2. AUV 开环动力学不稳定，需要主动控制才能保持稳定
3. 仅使用 tracking reward 不足以引导学习

这不是 PPO 或 RL 算法的问题，而是环境设计的问题。需要修复上述问题后再进行训练测试。
