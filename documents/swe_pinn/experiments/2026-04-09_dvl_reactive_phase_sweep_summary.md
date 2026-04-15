---
title: DVL-Reactive 相位扫频实验纪要
version: 1.0.0
created: 2026-04-09
updated: 2026-04-09
author: Codex
status: review
---

# DVL-Reactive 相位扫频实验纪要

> 本文档记录 `DVL-Reactive` 补齐后的第一轮相位扫频实验，目的不是追求更漂亮的数字，而是回答一个更关键的问题：
>
> **在当前合成海峡场景里，局部短视感知是否已经足够强，以至于前瞻规划的优势被压缩了？**

---

## 1. 本轮工作

本轮已完成两部分：

1. 在 `run_optimal_planning_comparison.py` 中实现 `DVL-Reactive`
2. 对 `start_t_h = {0, 3, 6, 9}` 做起航时相 sweep

`DVL-Reactive` 的当前定义：

- 只读取当前位置局部流速
- 采用 LOS 方向的局部侧滑补偿
- 动作空间被约束到与 `TimeExpandedAStar` 相同的离散航向集合，避免因为控制分辨率更高而虚高
- `time` 模式选择局部最快前向推进
- `energy` 模式选择局部最高“前向推进 / 能量代理”比

---

## 2. 实验配置

命令模板：

```bash
conda run -n auv python -m algorithms.swe_pinn.run_optimal_planning_comparison \
    --device cpu \
    --start_t_h <phase> \
    --grid_resolution 500 \
    --time_step_h 0.2 \
    --max_expansions 12000 \
    --output_dir algorithms/swe_pinn/result/planning_round4_phase_sweep_start<phase>
```

扫频相位：

- `start_t_h = 0.0`
- `start_t_h = 3.0`
- `start_t_h = 6.0`
- `start_t_h = 9.0`

---

## 3. 时间模式结果

| 起航时相 | Baseline-Straight | DVL-Reactive | SWE-PINN + A* | Oracle + A* |
|----------|-------------------|--------------|---------------|-------------|
| `0.0 h` | `24.0000 h` | `5.0000 h` | `4.8000 h` | `4.9991 h` |
| `3.0 h` | `24.0000 h` | `3.3849 h` | `3.3861 h` | `3.4000 h` |
| `6.0 h` | `24.0000 h` | `2.1536 h` | `2.2000 h` | `2.1481 h` |
| `9.0 h` | `2.2000 h` | `2.2000 h` | `2.3168 h` | `2.2000 h` |

关键观察：

- 在 `start_t_h = 0.0` 时，`SWE-PINN + A*` 时间上优于 `DVL-Reactive`
- 在 `start_t_h = 3.0` 和 `6.0` 时，`DVL-Reactive` 与前瞻规划几乎重合
- 在 `start_t_h = 9.0` 时，连 `Baseline-Straight` 都已经很强，前瞻规划没有时间优势

---

## 4. 能量模式结果

| 起航时相 | Baseline-Straight | DVL-Reactive | SWE-PINN + A* | Oracle + A* |
|----------|-------------------|--------------|---------------|-------------|
| `0.0 h` | `291600.0` | `24480.0` | `24480.0` | `23760.0` |
| `3.0 h` | `291600.0` | `15780.0` | `16446.9` | `15840.0` |
| `6.0 h` | `291600.0` | `9803.2` | `10080.0` | `9840.8` |
| `9.0 h` | `26730.0` | `11520.0` | `12960.0` | `12240.0` |

关键观察：

- `start_t_h = 0.0` 时，`Oracle` 最省能，`SWE-PINN` 与 `DVL-Reactive` 持平
- `start_t_h = 3.0 / 6.0` 时，`DVL-Reactive` 略优于 `SWE-PINN + A*`
- `start_t_h = 9.0` 时，`DVL-Reactive` 甚至优于当前 `SWE-PINN + A*`

---

## 5. 最重要结论

### 5.1 `DVL-Reactive` 已经不是缺失基线

从代码和实验上看，规划层主表现在已经拥有：

- `Baseline-Straight`
- `DVL-Reactive`
- `SWE-PINN + A*`
- `Oracle + A*`

因此“规划层缺一个合理短视对照”的问题已经解决。

### 5.2 当前海峡场景对“前瞻能力”的区分度不够

本轮最值得重视的不是某一行数值，而是整体现象：

- `DVL-Reactive` 在多个相位下都非常接近 `Oracle`
- `SWE-PINN + A*` 并没有稳定拉开 `DVL-Reactive`
- 某些时相下，`Baseline-Straight` 本身就足够强

这说明当前场景更像是：

- 单通道
- 目标几乎总在前方
- 流场主导方向比较规则

在这种设置下，局部感知已经足以维持接近最优的过境行为。

### 5.3 下一步重点应该转向“任务设计增强”

如果想真正证明“预知潮汐涨退”带来的前瞻优势，下一步更应该做：

1. 增强场景的时相依赖
2. 增强横向路径选择的重要性
3. 提供“等待/绕行/借道强流带”才有意义的任务

而不是继续微调当前 A* 细节。

---

## 6. 建议的下一轮任务增强

优先级建议如下：

1. 改起终点设计
   - 让直线路径穿越更强逆流区
   - 让横向绕行变得有价值
2. 增强空间非均匀性
   - 提高中心急流与边缘缓流的反差
   - 引入更明显的横向流速梯度
3. 增加“等待”动作
   - 当前所有方法都默认持续推进
   - 若允许等待，前瞻规划的优势会更容易体现
4. 做多任务点主表
   - 不再只用单一起终点对

---

## 7. 相关结果目录

- `algorithms/swe_pinn/result/planning_round3_dvl_smoke`
- `algorithms/swe_pinn/result/planning_round4_phase_sweep_start0`
- `algorithms/swe_pinn/result/planning_round4_phase_sweep_start3`
- `algorithms/swe_pinn/result/planning_round4_phase_sweep_start6`
- `algorithms/swe_pinn/result/planning_round4_phase_sweep_start9`
