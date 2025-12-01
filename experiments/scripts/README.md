# Safe RL 实验脚本

本目录包含 Safe RL 实验的各类脚本。

**详细文档**: 请查看 [documents/20251201_scripts_documentation.md](../../documents/20251201_scripts_documentation.md)

## 快速参考

| 脚本 | 功能 |
|------|------|
| `run_experiments.sh` | 主实验运行入口 |
| `batch_run_exp1.sh` | Exp1 批量运行 |
| `batch_run_exp2.sh` | Exp2 批量运行 |
| `run_exp2_parallel.sh` | Exp2 并行运行 |
| `monitor_exp*.sh` | 训练监控 |
| `advanced_monitor.py` | 高级监控 |

## 快速开始

```bash
# 验证环境
./run_experiments.sh test

# 运行 Exp1
nohup ./batch_run_exp1.sh > exp1_output.log 2>&1 &

# 并行运行 Exp2
nohup ./run_exp2_parallel.sh 3 > exp2_output.log 2>&1 &

# 监控进度
./monitor_exp2_parallel.sh --watch
```
