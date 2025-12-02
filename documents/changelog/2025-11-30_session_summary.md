# Gym-Ocean 开发会话总结

**日期**: 2025-11-30
**内容**: Baseline实现 + Safe RL研究规划

---

## 一、Baseline实现

### 1.1 强化学习Baseline

本次会话实现了基于stable-baselines3的RL训练框架：

**支持的算法**：
- PPO (Proximal Policy Optimization)
- SAC (Soft Actor-Critic)

**文件结构**：
```
baselines/
├── train.py           # 统一训练入口
├── evaluate.py        # 模型评估脚本
├── configs/
│   ├── ppo.yaml       # PPO超参数配置
│   └── sac.yaml       # SAC超参数配置
└── results/           # 训练结果（自动生成）
```

**使用方式**：
```bash
# 训练
python3 baselines/train.py --task path_following --algo ppo
python3 baselines/train.py --task hover --algo sac

# 评估
python3 baselines/evaluate.py --model baselines/results/xxx/best_model.zip
```

**功能特性**：
- TensorBoard日志记录
- 最佳模型自动保存
- 定期checkpoint（每50K步）
- YAML配置文件管理超参数

### 1.2 传统控制Baseline

实现了4种传统控制器作为对比baseline：

**PathFollowing任务**：
| 控制器 | 文件 | 方法 |
|--------|------|------|
| PID | `classical/path_following/pid.py` | LOS导引 + 三通道PID |
| MPC | `classical/path_following/mpc.py` | 滚动时域优化（scipy） |

**Hover任务**：
| 控制器 | 文件 | 方法 |
|--------|------|------|
| PID | `classical/hover/pid.py` | 位置PID + 姿态PID |
| LQR | `classical/hover/lqr.py` | 线性二次调节器 |

**文件结构**：
```
baselines/classical/
├── evaluate.py                    # 统一评估脚本
├── path_following/
│   ├── pid.py                     # LOS + PID
│   └── mpc.py                     # MPC
└── hover/
    ├── pid.py                     # 位置/姿态PID
    └── lqr.py                     # LQR
```

**使用方式**：
```bash
# 列出可用控制器
python3 baselines/classical/evaluate.py --list

# 评估
python3 baselines/classical/evaluate.py --task path_following --controller pid
python3 baselines/classical/evaluate.py --task hover --controller lqr --verbose
```

**当前状态**：
- 框架完整可运行
- 控制器参数未调优，成功率较低
- 可作为Safe RL论文的对比baseline

---

## 二、研究方向讨论

### 2.1 Gym-Ocean项目能力总结

**任务类型**（4种）：
- PathFollowing: 路径跟踪
- Hover: 定点悬停
- TrajectoryTracking: 轨迹跟踪（含时间约束）
- Docking: 对接任务

**环境特色**：
- 多尺度海流模型（均流 + 涡旋 + 湍流）
- 6-DOF AUV动力学（完整水动力）
- 模块化奖励系统（11种组件）
- Safe RL原生支持（5种Cost组件）

**独特优势**：
1. 三层海流模型（大多数仿真器只有均匀流）
2. Cost与Reward分离的Safe RL支持
3. 专业级AUV动力学模型

### 2.2 三个研究方向

**方向1: Safe RL在AUV中的应用**（已选定）
- 核心：约束RL保证操作安全
- 约束：碰撞、速度、姿态、能量
- 优势：Safe RL热门 + 实际需求明确

**方向2: 多尺度海流干扰下的鲁棒控制**
- 核心：RL策略对不同尺度扰动的适应性
- 利用独特的三层海流模型
- 可与方向1结合

**方向3: 能效优化导航**
- 核心：最小化能耗完成任务
- 利用海流进行能量优化
- 可与方向1/2结合

---

## 三、Safe RL研究计划（方向1）

### 3.1 论文定位

**目标期刊**: Ocean Engineering (IF: 5.0, 中科院2区)

**论文标题**:
> "Safe Reinforcement Learning for AUV Path Following with Multiple Operational Constraints in Ocean Environments"

**论文类型**: 应用 + 方法型

**核心贡献**：
1. 面向AUV的多约束Safe RL框架
2. 系统分析不同约束对策略的影响
3. 多海况环境下的验证（轻度结合方向2）
4. 与传统控制方法的对比

### 3.2 技术方案

**算法选择**: 自实现PPO-Lagrangian
- 可控性强
- 理解深入
- 便于论文描述

**约束建模**：
| 约束类型 | 阈值 | Cost函数 |
|----------|------|----------|
| 碰撞 | d_safe = 3m | c = 1 if d < 3m else 0 |
| 速度 | v_max = 3m/s | c = max(0, \|v\| - 3) / 3 |
| 姿态 | θ_max = 30° | c = max(0, \|θ\| - 30°) / 30° |
| 能量 | P_max = 150W | c = max(0, P - 150) / 150 |

**Cost Limit**: 25（每回合预算）

### 3.3 实验设计

**实验1: Safe RL必要性验证**
- 对比: PPO vs PPO+reward shaping vs PPO-Lagrangian
- 目的: 证明显式约束优化的优势

**实验2: 多约束影响分析**
- 配置: C1(碰撞) → C2(+速度) → C3(+姿态) → C4(+能量)
- 目的: 分析约束间相互影响

**实验3: 多海况泛化**
- 训练: beginner (calm)
- 测试: beginner, intermediate, expert
- 目的: 验证安全策略泛化能力

**实验4: 传统控制对比**
- 方法: PID, MPC, PPO-Lagrangian
- 维度: 约束满足率、成功率、鲁棒性

### 3.4 图表规划

**学习曲线图**：
- Episode Reward曲线
- Episode Cost曲线
- 约束满足率曲线

**对比柱状图**：
- 成功率对比
- 平均Cost对比
- 各约束违反次数

**轨迹图**：
- 不同方法的路径对比
- 安全/危险区域可视化

**控制对比图**：
- 控制输入时序（thrust, rudder, elevator）
- 不同方法的控制平滑度

**误差对比图**：
- Cross-track error时序
- Heading error时序
- 各方法误差统计（boxplot）

### 3.5 时间规划（2个月）

| 周次 | 任务 | 产出 |
|------|------|------|
| 1 | PPO-Lag实现 + 环境完善 | 可运行的训练pipeline |
| 2-3 | 实验1：算法对比 | 算法对比结果 |
| 4 | 实验2：多约束分析 | 约束影响分析 |
| 5 | 实验3&4：泛化+传统对比 | 对比分析结果 |
| 6 | 补充实验 + 结果整理 | 完整实验结果 |
| 7-8 | 论文撰写 | 论文初稿 |

---

## 四、代码提交记录

**提交信息**:
```
a706f0c feat: add baseline implementations for RL and classical control
```

**新增文件** (12个):
- `baselines/README.md`
- `baselines/train.py`
- `baselines/evaluate.py`
- `baselines/configs/ppo.yaml`
- `baselines/configs/sac.yaml`
- `baselines/classical/evaluate.py`
- `baselines/classical/path_following/__init__.py`
- `baselines/classical/path_following/pid.py`
- `baselines/classical/path_following/mpc.py`
- `baselines/classical/hover/__init__.py`
- `baselines/classical/hover/pid.py`
- `baselines/classical/hover/lqr.py`

---

## 五、下一步工作

1. **实现PPO-Lagrangian框架**
   - Actor-Critic网络
   - Lagrange乘子更新
   - Cost advantage计算

2. **完善实验结构**
   - 实验配置管理
   - 结果记录与可视化
   - 图表生成脚本

3. **开始实验**
   - 按计划执行4组实验
   - 收集数据并分析

---

## 附录：关键命令速查

```bash
# RL训练
python3 baselines/train.py --task path_following --algo ppo

# RL评估
python3 baselines/evaluate.py --model baselines/results/xxx/best_model.zip

# 传统控制评估
python3 baselines/classical/evaluate.py --task path_following --controller pid

# TensorBoard
tensorboard --logdir baselines/results/xxx/logs
```
