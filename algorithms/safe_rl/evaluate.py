#!/usr/bin/env python3
"""
Safe RL 评估脚本。

支持：
- Safe RL 模型评估（含约束指标）
- 传统方法对比评估
- 多种子统计分析
- 结果可视化

使用示例:
    # 评估 Safe RL 模型
    python safe_rl/evaluate.py \
        --model results/safe_rl/final_model.zip \
        --scenario terrain_following/safe_rl/stage4_obstacles \
        --episodes 50 \
        --output results/evaluation.json
    
    # 多种子统计评估
    python safe_rl/evaluate.py \
        --model results/safe_rl/final_model.zip \
        --scenario terrain_following/safe_rl/stage4_obstacles \
        --episodes 20 \
        --seeds 42,123,456,789,1000

Author: Wang Zihao
Date: 2026-01-04
"""

import argparse
import json
import os
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# 添加项目根目录到路径
PROJECT_ROOT = Path(__file__).parent.parent.parent
RESULT_ROOT = Path(__file__).parent / 'result'
sys.path.insert(0, str(PROJECT_ROOT))


@dataclass
class EpisodeResult:
    """单个 episode 评估结果。"""
    
    episode_id: int
    seed: int
    
    # 性能指标
    reward: float
    success: bool
    steps: int
    
    # 路径跟踪指标
    avg_cross_track_error: float = 0.0
    avg_heading_error: float = 0.0
    avg_clearance_error: float = 0.0
    final_progress: float = 0.0
    
    # 安全指标
    total_cost: float = 0.0
    avg_cost: float = 0.0
    max_cost: float = 0.0
    constraint_violations: int = 0
    hard_violations: int = 0
    soft_violations: int = 0
    min_clearance: float = float('inf')
    collided: bool = False
    per_constraint_violations: Dict[str, int] = field(default_factory=dict)
    per_constraint_severity: Dict[str, float] = field(default_factory=dict)
    energy_per_meter: float = 0.0
    task_metrics: Dict[str, Any] = field(default_factory=dict)
    
    # 时间统计
    avg_inference_time: float = 0.0


@dataclass
class EvaluationResult:
    """评估结果汇总。"""
    
    scenario: str
    model_path: str
    n_episodes: int
    seeds: List[int]
    task: str = ''
    algorithm: str = 'CA-MT-SafePPO'
    
    # 性能统计
    success_rate: float = 0.0
    avg_reward: float = 0.0
    std_reward: float = 0.0
    avg_steps: float = 0.0
    
    # 路径跟踪统计
    avg_cross_track_error: float = 0.0
    avg_heading_error: float = 0.0
    avg_clearance_error: float = 0.0
    avg_progress: float = 0.0
    
    # 安全统计 (核心)
    constraint_satisfaction_rate: float = 0.0
    avg_cost: float = 0.0
    episode_cost: float = 0.0
    std_cost: float = 0.0
    max_cost: float = 0.0
    collision_rate: float = 0.0
    avg_min_clearance: float = 0.0
    per_constraint_violation_rate: Dict[str, float] = field(default_factory=dict)
    per_constraint_severity: Dict[str, float] = field(default_factory=dict)
    energy_per_meter: float = 0.0
    task_metrics: Dict[str, Any] = field(default_factory=dict)
    
    # 详细结果
    episodes: List[EpisodeResult] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        """转为字典。"""
        result = {k: v for k, v in asdict(self).items() if k != 'episodes'}
        result['seed'] = self.seeds[0] if len(self.seeds) == 1 else self.seeds
        result['csr'] = self.constraint_satisfaction_rate
        result['episodes'] = [asdict(e) for e in self.episodes]
        return result
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'EvaluationResult':
        """从字典创建。"""
        episodes = [EpisodeResult(**e) for e in data.pop('episodes', [])]
        return cls(**data, episodes=episodes)


def evaluate_model(
    model_path: str,
    scenario: str,
    n_episodes: int = 50,
    seeds: Optional[List[int]] = None,
    deterministic: bool = True,
    render: bool = False,
    verbose: int = 1,
) -> EvaluationResult:
    """
    评估 Safe RL 模型。
    
    Args:
        model_path: 模型路径
        scenario: 场景配置路径
        n_episodes: 评估 episode 数
        seeds: 随机种子列表
        deterministic: 是否使用确定性策略
        render: 是否渲染
        verbose: 输出详细程度
    
    Returns:
        评估结果
    """
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    
    from algorithms.safe_rl.algorithms import CAMTSafePPO
    from algorithms.safe_rl.train import make_safe_env
    from gym_ocean.config import Config
    
    # 设置种子
    if seeds is None:
        seeds = [42]
    
    # 加载模型
    if verbose > 0:
        print(f"Loading model: {model_path}")
    
    # 创建环境
    env_config = Config.from_yaml(scenario)
    env_fn = make_safe_env(scenario, cost_limit=25.0, seed=seeds[0], rank=0)
    env = DummyVecEnv([env_fn])
    
    # 尝试加载归一化参数
    model_file = Path(model_path)
    exp_dir = model_file.parent
    normalize_path = exp_dir / 'vec_normalize.pkl'
    
    if normalize_path.exists():
        if verbose > 0:
            print(f"Loading normalization: {normalize_path}")
        env = VecNormalize.load(str(normalize_path), env)
        env.training = False
        env.norm_reward = False
    
    # 加载模型
    meta_constraints = env_config.constraints
    model = CAMTSafePPO.load(
        model_path,
        env=env,
        constraint_names=list(meta_constraints.enabled),
        constraint_limits={name: meta_constraints.limit(name) for name in meta_constraints.enabled},
        constraint_priorities={name: meta_constraints.priority(name) for name in meta_constraints.enabled},
    )
    
    # 评估
    episodes = []
    
    for seed_idx, seed in enumerate(seeds):
        episodes_per_seed = n_episodes // len(seeds)
        if seed_idx < n_episodes % len(seeds):
            episodes_per_seed += 1
        
        np.random.seed(seed)
        
        for ep in range(episodes_per_seed):
            episode_result = _evaluate_episode(
                model, env, seed, ep,
                deterministic=deterministic,
                render=render,
            )
            episodes.append(episode_result)
            
            if verbose > 0 and (ep + 1) % 10 == 0:
                print(f"Seed {seed}: {ep + 1}/{episodes_per_seed} episodes")
    
    env.close()
    
    # 汇总统计
    result = _compute_statistics(episodes, scenario, model_path, seeds, task=env_config.task)
    
    if verbose > 0:
        _print_summary(result)
    
    return result


def _evaluate_episode(
    model,
    env,
    seed: int,
    episode_id: int,
    deterministic: bool = True,
    render: bool = False,
) -> EpisodeResult:
    """评估单个 episode。"""
    import time
    
    obs = env.reset()
    
    total_reward = 0.0
    total_cost = 0.0
    costs = []
    clearances = []
    cross_track_errors = []
    heading_errors = []
    clearance_errors = []
    constraint_violations = 0
    hard_violations = 0
    soft_violations = 0
    inference_times = []
    per_constraint_violations: Dict[str, int] = {}
    per_constraint_severity: Dict[str, float] = {}
    last_task_metrics: Dict[str, Any] = {}
    total_energy = 0.0
    final_distance_proxy = 0.0
    
    done = np.array([False])
    step = 0
    success = False
    collided = False
    final_progress = 0.0
    
    while not bool(done[0]):
        # 推理
        start_time = time.time()
        action, _ = model.predict(obs, deterministic=deterministic)
        inference_times.append(time.time() - start_time)
        
        obs, reward, done, info = env.step(action)
        
        total_reward += float(reward[0])
        step += 1
        
        # 提取 info
        info = info[0] if isinstance(info, list) else info
        
        # 约束信息
        cost_terms = info.get('cost_terms', {})
        cost = float(cost_terms.get('total', info.get('cost', 0.0)))
        costs.append(cost)
        total_cost += cost
        
        if cost_terms.get('any_violation', cost > 0):
            constraint_violations += 1
        
        if cost_terms.get('hard_violation', False):
            hard_violations += 1
        if cost_terms.get('soft_violation', False):
            soft_violations += 1
        
        values = cost_terms.get('values', {})
        for key in ('collision', 'seafloor', 'surface'):
            value = values.get(key)
            if isinstance(value, (int, float)) and np.isfinite(value):
                clearances.append(float(value))
        for name, violated in cost_terms.get('violations', {}).items():
            if violated:
                per_constraint_violations[name] = per_constraint_violations.get(name, 0) + 1
        for name, severity in cost_terms.get('normalized_components', {}).items():
            per_constraint_severity[name] = per_constraint_severity.get(name, 0.0) + float(severity)
        
        # 跟踪信息
        task_metrics = info.get('task_metrics', {})
        last_task_metrics = dict(task_metrics)
        cross_track_errors.append(abs(task_metrics.get('cross_track_error', 0.0)))
        heading_errors.append(abs(task_metrics.get('heading_error', 0.0)))
        clearance_errors.append(abs(task_metrics.get('clearance_error', 0.0)))
        final_progress = float(task_metrics.get('progress', 0.0))
        total_energy = max(total_energy, float(task_metrics.get('total_energy', 0.0) or 0.0))
        final_distance_proxy = max(final_distance_proxy, abs(final_progress))
        
        # 碰撞检测
        if info.get('collision', {}).get('collided', False):
            collided = True
        if cost_terms.get('violations', {}).get('collision_event', False):
            collided = True
        
        # Episode 结束
        if 'episode' in info:
            success = info['episode'].get('success', False)
        
        if render:
            env.render()
    
    return EpisodeResult(
        episode_id=episode_id,
        seed=seed,
        reward=total_reward,
        success=success,
        steps=step,
        avg_cross_track_error=np.mean(cross_track_errors) if cross_track_errors else 0.0,
        avg_heading_error=np.mean(heading_errors) if heading_errors else 0.0,
        avg_clearance_error=np.mean(clearance_errors) if clearance_errors else 0.0,
        final_progress=final_progress,
        total_cost=total_cost,
        avg_cost=np.mean(costs) if costs else 0.0,
        max_cost=max(costs) if costs else 0.0,
        constraint_violations=constraint_violations,
        hard_violations=hard_violations,
        soft_violations=soft_violations,
        min_clearance=min(clearances) if clearances else 0.0,
        collided=collided,
        per_constraint_violations=per_constraint_violations,
        per_constraint_severity={
            name: value / max(step, 1) for name, value in per_constraint_severity.items()
        },
        energy_per_meter=(
            total_energy / max(final_distance_proxy, 1e-6)
            if total_energy > 0.0 and final_distance_proxy > 0.0 else 0.0
        ),
        task_metrics=last_task_metrics,
        avg_inference_time=np.mean(inference_times) if inference_times else 0.0,
    )


def _compute_statistics(
    episodes: List[EpisodeResult],
    scenario: str,
    model_path: str,
    seeds: List[int],
    task: str,
) -> EvaluationResult:
    """计算汇总统计。"""
    n_episodes = len(episodes)
    
    rewards = [e.reward for e in episodes]
    costs = [e.avg_cost for e in episodes]
    episode_costs = [e.total_cost for e in episodes]
    successes = [e.success for e in episodes]
    collisions = [e.collided for e in episodes]
    violations = [e.constraint_violations for e in episodes]
    steps = [e.steps for e in episodes]
    clearances = [e.min_clearance for e in episodes]
    per_constraint_counts: Dict[str, int] = {}
    per_constraint_severity: Dict[str, List[float]] = {}
    task_metric_values: Dict[str, List[float]] = {}
    for episode in episodes:
        for name, count in episode.per_constraint_violations.items():
            per_constraint_counts[name] = per_constraint_counts.get(name, 0) + count
        for name, value in episode.per_constraint_severity.items():
            per_constraint_severity.setdefault(name, []).append(value)
        for name, value in episode.task_metrics.items():
            if isinstance(value, (int, float, np.floating, np.integer)):
                task_metric_values.setdefault(name, []).append(float(value))
    
    # 约束满足率
    total_steps = sum(e.steps for e in episodes)
    total_violations = sum(e.constraint_violations for e in episodes)
    csr = 1.0 - (total_violations / total_steps) if total_steps > 0 else 1.0
    
    return EvaluationResult(
        scenario=scenario,
        model_path=model_path,
        n_episodes=n_episodes,
        seeds=seeds,
        task=task,
        algorithm='CA-MT-SafePPO',
        
        # 性能统计
        success_rate=np.mean(successes),
        avg_reward=np.mean(rewards),
        std_reward=np.std(rewards),
        avg_steps=np.mean(steps),
        
        # 路径跟踪统计
        avg_cross_track_error=np.mean([e.avg_cross_track_error for e in episodes]),
        avg_heading_error=np.mean([e.avg_heading_error for e in episodes]),
        avg_clearance_error=np.mean([e.avg_clearance_error for e in episodes]),
        avg_progress=np.mean([e.final_progress for e in episodes]),
        
        # 安全统计
        constraint_satisfaction_rate=csr,
        avg_cost=np.mean(costs),
        episode_cost=np.mean(episode_costs),
        std_cost=np.std(costs),
        max_cost=max(e.max_cost for e in episodes),
        collision_rate=np.mean(collisions),
        avg_min_clearance=np.mean(clearances),
        per_constraint_violation_rate={
            name: count / total_steps if total_steps > 0 else 0.0
            for name, count in per_constraint_counts.items()
        },
        per_constraint_severity={
            name: float(np.mean(values))
            for name, values in per_constraint_severity.items()
        },
        energy_per_meter=float(np.mean([e.energy_per_meter for e in episodes])),
        task_metrics={
            name: float(np.mean(values))
            for name, values in task_metric_values.items()
        },
        
        episodes=episodes,
    )


def _print_summary(result: EvaluationResult) -> None:
    """打印评估摘要。"""
    print(f"\n{'='*60}")
    print(f"Evaluation Summary")
    print(f"{'='*60}")
    print(f"Scenario: {result.scenario}")
    print(f"Episodes: {result.n_episodes}")
    print(f"Seeds: {result.seeds}")
    print(f"\n--- Performance ---")
    print(f"Success Rate: {result.success_rate:.2%}")
    print(f"Avg Reward: {result.avg_reward:.2f} ± {result.std_reward:.2f}")
    print(f"Avg Steps: {result.avg_steps:.1f}")
    print(f"\n--- Safety (Core Metrics) ---")
    print(f"Constraint Satisfaction Rate: {result.constraint_satisfaction_rate:.2%}")
    print(f"Avg Cost: {result.avg_cost:.4f} ± {result.std_cost:.4f}")
    print(f"Max Cost: {result.max_cost:.4f}")
    print(f"Collision Rate: {result.collision_rate:.2%}")
    print(f"Avg Min Clearance: {result.avg_min_clearance:.2f}m")
    print(f"\n--- Path Tracking ---")
    print(f"Avg Cross-Track Error: {result.avg_cross_track_error:.2f}m")
    print(f"Avg Clearance Error: {result.avg_clearance_error:.2f}m")
    print(f"Avg Progress: {result.avg_progress:.2%}")
    print(f"{'='*60}\n")


def parse_args():
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(
        description='Safe RL Evaluation for AUV Terrain Following',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    
    parser.add_argument(
        '--model', '-m',
        type=str,
        required=True,
        help='模型路径',
    )
    parser.add_argument(
        '--scenario', '-s',
        type=str,
        default='terrain_following/safe_rl/stage4_obstacles',
        help='场景配置路径',
    )
    parser.add_argument(
        '--episodes', '-n',
        type=int,
        default=50,
        help='评估 episode 数',
    )
    parser.add_argument(
        '--seeds',
        type=str,
        default='42',
        help='随机种子列表（逗号分隔）',
    )
    parser.add_argument(
        '--output', '-o',
        type=str,
        default=None,
        help='结果输出路径（JSON）',
    )
    parser.add_argument(
        '--deterministic',
        action='store_true',
        default=True,
        help='使用确定性策略',
    )
    parser.add_argument(
        '--render',
        action='store_true',
        default=False,
        help='渲染环境',
    )
    parser.add_argument(
        '--verbose', '-v',
        type=int,
        default=1,
        help='输出详细程度',
    )
    
    return parser.parse_args()


def main():
    """主函数。"""
    args = parse_args()
    
    # 解析种子
    seeds = [int(s) for s in args.seeds.split(',')]
    
    output_path = args.output
    if output_path is None:
        model_name = Path(args.model).resolve().parent.name
        output_path = str(RESULT_ROOT / model_name / 'evaluation.json')
    
    # 评估
    result = evaluate_model(
        model_path=args.model,
        scenario=args.scenario,
        n_episodes=args.episodes,
        seeds=seeds,
        deterministic=args.deterministic,
        render=args.render,
        verbose=args.verbose,
    )
    
    # 保存结果
    if output_path is not None:
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        
        # 转换 numpy 类型为 Python 原生类型
        def convert_to_serializable(obj):
            if isinstance(obj, dict):
                return {k: convert_to_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_serializable(v) for v in obj]
            elif isinstance(obj, (np.floating, np.integer)):
                return float(obj) if isinstance(obj, np.floating) else int(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            return obj
        
        with open(output_path, 'w') as f:
            json.dump(convert_to_serializable(result.to_dict()), f, indent=2)
        
        if args.verbose > 0:
            print(f"Results saved to: {output_path}")


if __name__ == '__main__':
    main()
