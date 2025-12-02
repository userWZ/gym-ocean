# Safe RL 实验脚本文档

> 生成时间: 2024-12-01

本目录包含 Safe RL 实验的各类脚本，包括批量训练、监控、通知等功能。

---

## 目录结构

```
experiments/scripts/
├── README.md                    # 本文档
├── run_experiments.sh           # 主实验运行脚本
├── batch_run_exp1.sh            # Exp1 批量运行脚本
├── batch_run_exp1_enhanced.sh   # Exp1 增强版批量脚本
├── batch_run_exp2.sh            # Exp2 批量运行脚本
├── run_exp2_parallel.sh         # Exp2 并行运行脚本
├── parallel_train.sh            # 通用并行训练脚本
├── monitor_exp1.sh              # Exp1 监控脚本
├── monitor_exp2.sh              # Exp2 监控脚本
├── monitor_exp2_parallel.sh     # Exp2 并行监控脚本
├── advanced_monitor.py          # 高级监控工具
├── email_notifier.py            # 邮件通知工具
└── auto_restart.sh              # 自动重启脚本
```

---

## 脚本详细说明

### 1. 主实验运行脚本

#### `run_experiments.sh`

**功能**: 统一的实验运行入口，支持运行所有实验类型。

**用法**:
```bash
./run_experiments.sh [command]
```

**支持的命令**:
| 命令 | 说明 |
|------|------|
| `exp1` | 运行实验1：主方法对比 (PPO-Lag vs baselines) |
| `exp2` | 运行实验2：Cost Limit 消融实验 |
| `exp3` | 运行实验3：约束类型消融实验 |
| `exp4` | 运行实验4：场景泛化训练 |
| `exp6` | 运行实验6：长期稳定性测试 |
| `test` | 快速测试 (5000步) |
| `all` | 运行所有实验 |
| `help` | 显示帮助信息 |

**示例**:
```bash
./run_experiments.sh test    # 快速验证
./run_experiments.sh exp1    # 运行主实验
./run_experiments.sh all     # 运行全部
```

---

### 2. 批量运行脚本

#### `batch_run_exp1.sh`

**功能**: 批量运行 Exp1（方法对比实验），共15次运行。

**实验内容**:
- PPO-Lagrangian × 5 seeds
- PPO-Unconstrained × 5 seeds
- PPO-Penalty × 5 seeds

**用法**:
```bash
./batch_run_exp1.sh
```

**预计时间**: ~11小时

---

#### `batch_run_exp1_enhanced.sh`

**功能**: Exp1 增强版批量脚本，增加以下功能：
- 日志记录到文件
- 失败任务追踪
- 邮件通知（需配置）
- 自动备份结果
- 详细的完成统计

**用法**:
```bash
./batch_run_exp1_enhanced.sh
```

**输出文件**:
- `exp1_summary_YYYYMMDD_HHMMSS.txt`: 运行摘要
- `backups/exp1_YYYYMMDD_HHMMSS/`: 结果备份

---

#### `batch_run_exp2.sh`

**功能**: 批量运行 Exp2（Cost Limit 消融实验），共35次运行。

**实验内容**:
- 7个 cost limit 值 (10, 15, 20, 25, 30, 40, 50)
- 每个配置 5 seeds

**用法**:
```bash
./batch_run_exp2.sh
```

**输出**:
- 日志文件: `exp2_batch_YYYYMMDD_HHMMSS.log`
- 结果目录: `experiments/safe_rl/results/exp2_cost_*`

---

#### `run_exp2_parallel.sh`

**功能**: Exp2 并行训练脚本，同时运行多个实验。

**用法**:
```bash
./run_exp2_parallel.sh [并行数]

# 示例
./run_exp2_parallel.sh 3    # 3个并行进程
```

**参数**:
| 参数 | 默认值 | 说明 |
|------|--------|------|
| 并行数 | 3 | 同时运行的训练进程数 |

**输出**:
- 日志目录: `exp2_parallel_YYYYMMDD_HHMMSS/`
- 任务队列: `task_queue.txt`
- 状态文件: `status.txt`

---

#### `parallel_train.sh`

**功能**: 通用并行训练脚本，可用于任意实验配置。

**用法**:
```bash
./parallel_train.sh <并行数> <配置目录> <seeds>

# 示例
./parallel_train.sh 3 configs/exp2_cost_limit "42 123 456"
```

**参数**:
| 参数 | 默认值 | 说明 |
|------|--------|------|
| 并行数 | 2 | 同时运行的进程数 |
| 配置目录 | experiments/safe_rl/configs/exp2_cost_limit | 配置文件目录 |
| seeds | "42 123 456 789 1024" | 随机种子列表 |

**特性**:
- 支持 GNU parallel（如果已安装）
- 回退到后台进程并行

---

### 3. 监控脚本

#### `monitor_exp1.sh`

**功能**: Exp1 训练进度监控。

**用法**:
```bash
./monitor_exp1.sh
```

**显示内容**:
- 活跃训练进程数
- 各实验的训练步数
- 已完成实验数 (x/15)
- 运行状态

---

#### `monitor_exp2.sh`

**功能**: Exp2 训练进度监控，带彩色终端输出。

**用法**:
```bash
./monitor_exp2.sh          # 单次显示
./monitor_exp2.sh --watch  # 实时监控（每10秒刷新）
./monitor_exp2.sh -w       # 同上
```

**显示内容**:
- 进程状态
- 总体进度（进度条）
- 各 cost limit 完成情况
- 运行时间
- 最近日志
- GPU/CPU/内存状态

---

#### `monitor_exp2_parallel.sh`

**功能**: Exp2 并行训练监控，专为 `run_exp2_parallel.sh` 设计。

**用法**:
```bash
./monitor_exp2_parallel.sh          # 单次显示
./monitor_exp2_parallel.sh --watch  # 实时监控
```

**显示内容**:
- 并行进程数
- 各 cost limit 完成/运行状态
- 正在运行的实验详情
- GPU 利用率（彩色指示）
- 最近完成的实验

---

#### `advanced_monitor.py`

**功能**: Python 高级监控系统，提供详细的系统资源和训练进度监控。

**依赖**:
```bash
pip install psutil gputil pandas
```

**用法**:
```bash
# 单次运行
python advanced_monitor.py --once

# 持续监控（每60秒）
python advanced_monitor.py --interval 60

# 监控指定时长
python advanced_monitor.py --duration 3600  # 1小时

# 指定结果目录
python advanced_monitor.py --results-dir "experiments/safe_rl/results/exp2_*"
```

**参数**:
| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--interval` | 60 | 监控间隔（秒） |
| `--duration` | 无限 | 总监控时长（秒） |
| `--once` | - | 运行一次后退出 |
| `--results-dir` | exp1_* | 结果目录模式 |

**输出**:
- 终端实时显示
- JSON日志文件: `monitor_log_YYYYMMDD_HHMMSS.json`

---

### 4. 通知工具

#### `email_notifier.py`

**功能**: 邮件通知系统，在实验完成或失败时发送邮件。

**支持的邮箱服务**:
- Gmail
- QQ邮箱
- 163邮箱
- Outlook
- 新浪邮箱
- 自定义SMTP

**配置文件** (`email_config.json`):
```json
{
    "provider": "gmail",
    "sender_email": "your-email@gmail.com",
    "sender_password": "your-app-password",
    "receiver_email": "receiver@example.com"
}
```

**用法**:
```bash
# 创建示例配置
python email_notifier.py --create-config

# 发送测试邮件
python email_notifier.py --test --exp-name "Test Experiment"
```

**在代码中使用**:
```python
from email_notifier import EmailNotifier

notifier = EmailNotifier()

# 通知实验完成
notifier.notify_experiment_complete("Exp1", {
    'Total Runs': 15,
    'Completed': 15,
    'Failed': 0
})

# 通知实验失败
notifier.notify_experiment_failed("Exp1", "CUDA out of memory")
```

---

### 5. 其他工具

#### `auto_restart.sh`

**功能**: 检查并自动重启失败的实验（基础版本）。

**用法**:
```bash
./auto_restart.sh
```

**说明**: 当前为基础版本，检查各配置的运行数量并报告缺失的运行。

---

## 使用建议

### 快速开始

1. **验证环境**:
   ```bash
   ./run_experiments.sh test
   ```

2. **运行实验**:
   ```bash
   # 串行运行（稳定）
   nohup ./batch_run_exp1.sh > exp1_output.log 2>&1 &

   # 并行运行（高效）
   nohup ./run_exp2_parallel.sh 3 > exp2_parallel_output.log 2>&1 &
   ```

3. **监控进度**:
   ```bash
   # 实时监控
   ./monitor_exp2_parallel.sh --watch

   # 高级监控
   python advanced_monitor.py --interval 30
   ```

### GPU 利用率优化

如果 GPU 利用率较低（<50%），建议：
1. 增加并��进程数（2-4个）
2. 使用优化后的训练脚本 `train_optimized.py`
3. 参考 `GPU_OPTIMIZATION_PLAN.md`

### 长时间运行建议

1. 使用 `nohup` 或 `screen`/`tmux` 运行
2. 配置邮件通知
3. 定期使用监控脚本检查进度
4. 增强版脚本会自动备份结果

---

## 文件关系图

```
                    ┌─────────────────────┐
                    │  run_experiments.sh │ (主入口)
                    └──────────┬──────────┘
                               │
            ┌──────────────────┼──────────────────┐
            │                  │                  │
    ┌───────▼───────┐  ┌───────▼───────┐  ┌───────▼───────┐
    │batch_run_exp1 │  │batch_run_exp2 │  │parallel_train │
    │     .sh       │  │     .sh       │  │     .sh       │
    └───────┬───────┘  └───────┬───────┘  └───────┬───────┘
            │                  │                  │
            │          ┌───────▼───────┐          │
            │          │run_exp2_      │          │
            │          │parallel.sh    │          │
            │          └───────────────┘          │
            │                                     │
    ┌───────▼─────────────────────────────────────▼───────┐
    │                   train.py / train_optimized.py     │
    └─────────────────────────────────────────────────────┘
                               │
            ┌──────────────────┼──────────────────┐
            │                  │                  │
    ┌───────▼───────┐  ┌───────▼───────┐  ┌───────▼───────┐
    │ monitor_exp1  │  │ monitor_exp2  │  │   advanced    │
    │     .sh       │  │_parallel.sh   │  │  monitor.py   │
    └───────────────┘  └───────────────┘  └───────────────┘
```

---

## 注意事项

1. 所有脚本需要在项目根目录 `/home/wzh/gym-ocean` 下运行
2. 确保 `experiments/safe_rl/train.py` 存在且可执行
3. GPU 训练需要正确安装 PyTorch CUDA 版本
4. 邮件通知需要先创建 `email_config.json` 配置文件
5. 监控脚本的路径引用需要根据实际位置调整
