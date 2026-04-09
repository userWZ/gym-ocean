# Gym-Ocean Test Suite

面向环境稳定性、研究可复现性和接口一致性的测试系统。

## 目录结构

```text
tests/
├── conftest.py
├── unit/
│   ├── components/
│   ├── config/
│   ├── environment/
│   ├── envs/
│   ├── system/
│   ├── utils/
│   ├── vehicles/
│   └── visualization/
└── integration/
    ├── test_env_benchmark.py
    ├── test_info_contract.py
    ├── test_rl_smoke.py
    ├── test_complete_simulation.py
    ├── test_auv_integration.py
    └── ...
```

## 测试目标

- 保证 Gymnasium 接口和环境注册稳定
- 保证 `reset()` / `step()` / `info` contract 稳定
- 保证数值稳定性、可复现性和观测空间合法性
- 为 baseline、safe RL、residual RL 研究提供稳定基础

## 运行测试

```bash
pytest
```

```bash
pytest tests/unit/
```

```bash
pytest tests/integration/
```

```bash
pytest tests/integration/test_env_benchmark.py
pytest tests/integration/test_info_contract.py
```

```bash
pytest -m "not slow"
pytest -m integration
```

```bash
pytest tests/integration/test_rl_smoke.py -m slow
```

## 核心集成测试

- `test_env_benchmark.py`: 环境合规性、种子可复现性、奖励健康度、生命周期、性能基线
- `test_info_contract.py`: 统一 `info` contract 测试，覆盖 `task_name`、`episode`、`termination`、`reward_terms`、`cost_terms`
- `test_rl_smoke.py`: SB3 PPO 超短训练烟测

## 标记说明

- `unit`: 单元测试
- `integration`: 集成测试
- `slow`: 慢速测试，建议在常规开发中按需执行

## 建议流程

```bash
pytest tests/unit/
pytest tests/integration/test_env_benchmark.py
pytest tests/integration/test_info_contract.py
pytest -m "not slow"
```

## 覆盖率

```bash
pytest tests/ --cov=. --cov-report=html
```
