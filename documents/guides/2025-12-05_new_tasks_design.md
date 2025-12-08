# 新任务设计摘要：面积覆盖与管线跟踪

## 目标与场景
- **面积覆盖（Coverage / Lawnmower / CPP）**：在指定区域内达到高覆盖率、低重复率、合理能耗；适合测绘/扫海任务。
- **管线跟踪（Pipeline Following）**：沿管线/缆线中心或走廊前进，保持安全距离与姿态对齐；适合管线巡检/伴随航行。

## 骨架设计要点
- **任务类位置**：`gym_ocean/tasks/coverage/` 与 `gym_ocean/tasks/pipeline_following/`。
- **world 生成**：在 world/config 中生成区域网格/条带路径或管线路径+走廊宽度，任务类只消费生成结果；生成时检查可行性（不穿地形/障碍、不越安全深度）。
- **观测/信号**：
  - Coverage：当前条带/子区进度、覆盖率/新增覆盖、位置相对区域边界、安全裕度。
  - Pipeline：侧向/垂向偏差、走廊偏差、路径进度、姿态对齐误差。
- **奖励/成本**：
  - Coverage：新增覆盖为主，惩罚重复、越界/碰撞、能耗/时间，必要时加入姿态/高度稳定性成本。
  - Pipeline：走廊偏差与进度为主，惩罚超走廊、能耗/平滑度，加入安全成本（碰撞/越界）。
- **终止条件**：
  - Coverage：覆盖率达阈值、步数/能耗/时间上限、越界/安全违规。
  - Pipeline：偏差超限、步数上限、碰撞/越界。

## 配置示例（草案）
- Coverage (`config/coverage/default.yaml`):
  ```yaml
  task: coverage
  coverage:
    area: [[0,0], [200,0], [200,100], [0,100]]
    swath_width: 10.0
    max_steps: 2000
    safety_margin: 2.0
  world:
    ocean: { preset: moderate }
    terrain: { preset: flat }
    obstacles: { preset: sparse }
  ```
- Pipeline (`config/pipeline/default.yaml`):
  ```yaml
  task: pipeline_following
  pipeline:
    corridor_width: 5.0
    max_deviation: 10.0
    path:
      type: custom
      waypoints:
        - [0, 0, -20]
        - [200, 0, -20]
        - [400, 50, -30]
  world:
    ocean: { preset: moderate }
    terrain: { preset: slope }
    obstacles: { preset: none }
  ```

## DRL 与控制策略
- 建议保持“高层策略 + 低层跟随”：PathFollower/WaypointManager 负责低层几何跟随，智能体/控制器可在高层决策条带/子区切换、绕障/走廊调整。
- 奖励需量级可控，覆盖/偏差类奖励集中在 [-1,1] 级别，能耗/时间为小惩罚，安全违规为大惩罚或成本信号。

## 后续实施清单
1) 在 world 生成阶段添加可行性校验（路径/走廊/条带与地形/障碍/安全裕度的检查）。  
2) 实现 CoverageTask 与 PipelineFollowingTask 任务类骨架，并接入现有奖励/终止接口。  
3) 编写示例配置与最小测试（烟囱测试：环境可 reset/step；指标随推进更新；越界/偏差触发终止）。  
4) 视需要扩展可视化：覆盖率网格/条带、走廊与管线显示，便于调试和演示。
