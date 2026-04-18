"""
传统控制方法评估脚本。

评估 LOS-PID 和 SMC 控制器在地形跟踪任务上的性能，
与 Safe RL 方法进行对比。

运行示例：
    # 评估 LOS-PID
    python -m algorithms.baseline.classical.terrain_following.evaluate \
        --controller los_pid \
        --terrain_type gaussian \
        --num_episodes 50
    
    # 评估 SMC
    python -m algorithms.baseline.classical.terrain_following.evaluate \
        --controller smc \
        --use_adaptive \
        --terrain_type mixed \
        --num_episodes 50
    
    # 对比所有方法
    python -m algorithms.baseline.classical.terrain_following.evaluate \
        --compare_all \
        --output_dir evaluation_results/classical/

Author: Wang Zihao
Date: 2026-01-04
"""

import argparse
import json
import os
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml
import gymnasium as gym

# 添加项目根目录到路径
project_root = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(project_root))

from tqdm import tqdm
from algorithms.baseline.classical.terrain_following import (
    LOSPIDController,
    TerrainFollowingSMC,
    create_los_pid_controller,
    create_terrain_following_smc,
)






@dataclass
class EpisodeResult:
    """单个 episode 的评估结果。"""
    
    # 基本指标
    total_reward: float
    episode_length: int
    success: bool
    
    # 安全指标
    min_clearance: float
    mean_clearance: float
    constraint_violations: int
    collision: bool
    
    # 跟踪指标
    mean_cross_track_error: float
    max_cross_track_error: float
    path_progress: float
    
    # 控制指标
    mean_pitch_rate: float
    mean_yaw_rate: float
    control_effort: float


@dataclass
class EvaluationSummary:
    """评估汇总结果。"""
    
    controller_type: str
    terrain_type: str
    num_episodes: int
    
    # 奖励
    mean_reward: float
    std_reward: float
    
    # 成功率
    success_rate: float
    collision_rate: float
    
    # 安全指标
    mean_min_clearance: float
    constraint_violation_rate: float
    
    # 跟踪指标
    mean_cte: float  # Cross-Track Error
    mean_path_progress: float
    
    # 控制指标
    mean_control_effort: float


class ClassicalControlEvaluator:
    """传统控制方法评估器。"""
    
    def __init__(
        self,
        env_id: str = "Ocean-TerrainFollowing-v0",
        env_config: Optional[Dict[str, Any]] = None,
        target_clearance: float = 10.0,
        min_safe_clearance: float = 3.0,
    ):
        """
        初始化评估器。
        
        Args:
            env_id: Gymnasium 环境 ID
            env_config: 环境配置
            target_clearance: 目标离底高度
            min_safe_clearance: 最小安全高度
        """
        self.env_id = env_id
        self.env_config = env_config or {}
        self.target_clearance = target_clearance
        self.min_safe_clearance = min_safe_clearance
        
        # 创建环境
        self.env = gym.make(env_id, **self.env_config)
    
    def evaluate_controller(
        self,
        controller,
        num_episodes: int = 50,
        max_steps: int = 1000,
        render: bool = False,
        seed: Optional[int] = None,
    ) -> Tuple[List[EpisodeResult], EvaluationSummary]:
        """
        评估单个控制器。
        
        Args:
            controller: 控制器实例
            num_episodes: 评估 episode 数
            max_steps: 每个 episode 最大步数
            render: 是否渲染
            seed: 随机种子
        
        Returns:
            (episode 结果列表, 汇总结果)
        """
        results = []
        
        for ep in tqdm(range(num_episodes), desc="Evaluating"):
            ep_seed = seed + ep if seed is not None else None
            result = self._run_episode(
                controller, max_steps, render, ep_seed
            )
            results.append(result)
        
        # 汇总
        summary = self._summarize_results(
            results,
            controller_type=type(controller).__name__,
            terrain_type=self.env_config.get('terrain_type', 'unknown'),
        )
        
        return results, summary
    
    def _run_episode(
        self,
        controller,
        max_steps: int,
        render: bool,
        seed: Optional[int],
    ) -> EpisodeResult:
        """运行单个 episode。"""
        obs, info = self.env.reset(seed=seed)
        controller.reset()
        
        total_reward = 0.0
        clearances = []
        cross_track_errors = []
        pitch_rates = []
        yaw_rates = []
        control_inputs = []
        constraint_violations = 0
        collision = False
        
        for step in range(max_steps):
            # 从观测中提取状态
            state = self._extract_state_from_obs(obs, info)
            
            # 计算控制动作
            action = self._compute_controller_action(controller, state, info)
            
            # 环境步进
            obs, reward, terminated, truncated, info = self.env.step(action)
            
            if render:
                self.env.render()
            
            total_reward += reward
            
            # 记录指标
            task_metrics = info.get('task_metrics', {})
            clearance = task_metrics.get('clearance', self.target_clearance)
            clearances.append(clearance)
            
            cte = task_metrics.get('cross_track_error', 0.0)
            cross_track_errors.append(abs(cte))
            
            # 角速度
            if 'pitch_rate' in task_metrics:
                pitch_rates.append(abs(task_metrics['pitch_rate']))
            if 'yaw_rate' in task_metrics:
                yaw_rates.append(abs(task_metrics['yaw_rate']))
            
            control_inputs.append(np.sum(np.abs(action)))
            
            # 检查约束违反
            if clearance < self.min_safe_clearance:
                constraint_violations += 1
            
            if clearance < 1.0:  # 碰撞阈值
                collision = True
            
            if terminated or truncated:
                break
        
        # 计算结果
        min_clearance = min(clearances) if clearances else 0.0
        mean_clearance = np.mean(clearances) if clearances else 0.0
        mean_cte = np.mean(cross_track_errors) if cross_track_errors else 0.0
        max_cte = max(cross_track_errors) if cross_track_errors else 0.0
        
        mean_pitch_rate = np.mean(pitch_rates) if pitch_rates else 0.0
        mean_yaw_rate = np.mean(yaw_rates) if yaw_rates else 0.0
        control_effort = np.mean(control_inputs) if control_inputs else 0.0
        
        path_progress = info.get('path_progress', 0.0)
        success = path_progress > 0.95 and not collision
        
        return EpisodeResult(
            total_reward=total_reward,
            episode_length=step + 1,
            success=success,
            min_clearance=min_clearance,
            mean_clearance=mean_clearance,
            constraint_violations=constraint_violations,
            collision=collision,
            mean_cross_track_error=mean_cte,
            max_cross_track_error=max_cte,
            path_progress=path_progress,
            mean_pitch_rate=mean_pitch_rate,
            mean_yaw_rate=mean_yaw_rate,
            control_effort=control_effort,
        )
    
    def _extract_state_from_obs(
        self,
        obs: np.ndarray,
        info: Dict[str, Any],
    ) -> Dict[str, Any]:
        """从观测中提取状态信息。"""
        # 这里需要根据实际环境的观测空间设计
        # 假设 info 中包含完整的状态信息
        return {
            'position': info.get('position', np.zeros(3)),
            'velocity': info.get('velocity', np.zeros(6)),
            'attitude': info.get('attitude', np.zeros(3)),
            'clearance': info.get('clearance', self.target_clearance),
            'path_progress': info.get('path_progress', 0.0),
            'terrain_gradient': info.get('terrain_gradient', 0.0),
        }
    
    def _compute_controller_action(
        self,
        controller,
        state: Dict[str, Any],
        info: Dict[str, Any],
    ) -> np.ndarray:
        """计算控制器动作。"""
        position = state['position']
        velocity = state['velocity']
        attitude = state['attitude']
        clearance = state['clearance']
        terrain_gradient = state['terrain_gradient']
        
        if isinstance(controller, LOSPIDController):
            # LOS-PID 需要路径信息
            path = info.get('path')
            progress = state['path_progress']
            
            if path is not None:
                action = controller.compute_action(
                    position=position,
                    velocity=velocity,
                    attitude=attitude,
                    clearance=clearance,
                    path=path,
                    progress=progress,
                    terrain_gradient=terrain_gradient,
                )
            else:
                # 无路径时使用简化控制
                action = self._simplified_control(state)
        
        elif isinstance(controller, TerrainFollowingSMC):
            # SMC 需要期望航向
            desired_heading = info.get('desired_heading', 0.0)
            
            action = controller.compute_action(
                position=position,
                velocity=velocity,
                attitude=attitude,
                clearance=clearance,
                desired_heading=desired_heading,
                terrain_gradient=terrain_gradient,
            )
        
        else:
            action = np.zeros(2, dtype=np.float32)
        
        return action
    
    def _simplified_control(self, state: Dict[str, Any]) -> np.ndarray:
        """简化控制（当路径信息不可用时）。"""
        clearance = state['clearance']
        attitude = state['attitude']
        
        # 简单的 P 控制
        altitude_error = self.target_clearance - clearance
        elevator = -0.1 * altitude_error
        
        # 保持航向
        rudder = 0.0
        
        return np.array([
            np.clip(elevator, -1.0, 1.0),
            np.clip(rudder, -1.0, 1.0),
        ], dtype=np.float32)
    
    def _summarize_results(
        self,
        results: List[EpisodeResult],
        controller_type: str,
        terrain_type: str,
    ) -> EvaluationSummary:
        """汇总评估结果。"""
        rewards = [r.total_reward for r in results]
        successes = [r.success for r in results]
        collisions = [r.collision for r in results]
        min_clearances = [r.min_clearance for r in results]
        violations = [r.constraint_violations for r in results]
        ctes = [r.mean_cross_track_error for r in results]
        progresses = [r.path_progress for r in results]
        efforts = [r.control_effort for r in results]
        
        return EvaluationSummary(
            controller_type=controller_type,
            terrain_type=terrain_type,
            num_episodes=len(results),
            mean_reward=np.mean(rewards),
            std_reward=np.std(rewards),
            success_rate=np.mean(successes),
            collision_rate=np.mean(collisions),
            mean_min_clearance=np.mean(min_clearances),
            constraint_violation_rate=np.mean([v > 0 for v in violations]),
            mean_cte=np.mean(ctes),
            mean_path_progress=np.mean(progresses),
            mean_control_effort=np.mean(efforts),
        )
    
    def close(self) -> None:
        """关闭环境。"""
        self.env.close()


def compare_controllers(
    env_config: Dict[str, Any],
    controllers: Dict[str, Any],
    num_episodes: int = 50,
    output_dir: str = "evaluation_results/classical",
) -> Dict[str, EvaluationSummary]:
    """
    对比多个控制器。
    
    Args:
        env_config: 环境配置
        controllers: 控制器字典 {名称: 控制器实例}
        num_episodes: 评估 episode 数
        output_dir: 输出目录
    
    Returns:
        各控制器的评估汇总
    """
    evaluator = ClassicalControlEvaluator(env_config=env_config)
    
    summaries = {}
    all_results = {}
    
    for name, controller in controllers.items():
        print(f"\n评估控制器: {name}")
        results, summary = evaluator.evaluate_controller(
            controller,
            num_episodes=num_episodes,
        )
        summaries[name] = summary
        all_results[name] = results
    
    evaluator.close()
    
    # 保存结果
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存汇总
    summary_path = os.path.join(output_dir, "comparison_summary.json")
    summary_dict = {k: asdict(v) for k, v in summaries.items()}
    with open(summary_path, 'w') as f:
        json.dump(summary_dict, f, indent=2)
    
    # 打印对比表格
    print("\n" + "=" * 80)
    print("控制器对比结果")
    print("=" * 80)
    
    headers = ["控制器", "成功率", "碰撞率", "平均奖励", "平均 CTE", "约束违反率"]
    row_format = "{:<20} {:<10} {:<10} {:<12} {:<12} {:<12}"
    
    print(row_format.format(*headers))
    print("-" * 80)
    
    for name, summary in summaries.items():
        print(row_format.format(
            name,
            f"{summary.success_rate:.2%}",
            f"{summary.collision_rate:.2%}",
            f"{summary.mean_reward:.2f}",
            f"{summary.mean_cte:.3f}",
            f"{summary.constraint_violation_rate:.2%}",
        ))
    
    return summaries


def main():
    """主函数。"""
    parser = argparse.ArgumentParser(description="传统控制方法评估")
    
    # 控制器选择
    parser.add_argument(
        "--controller",
        type=str,
        choices=["los_pid", "smc", "adaptive_smc"],
        default="los_pid",
        help="控制器类型",
    )
    
    parser.add_argument(
        "--compare_all",
        action="store_true",
        help="对比所有控制器",
    )
    
    # SMC 选项
    parser.add_argument(
        "--use_adaptive",
        action="store_true",
        help="使用自适应 SMC",
    )
    
    # 环境参数
    parser.add_argument(
        "--terrain_type",
        type=str,
        default="gaussian",
        choices=["gaussian", "sinusoidal", "mixed", "real"],
        help="地形类型",
    )
    
    parser.add_argument(
        "--target_clearance",
        type=float,
        default=10.0,
        help="目标离底高度",
    )
    
    # 评估参数
    parser.add_argument(
        "--num_episodes",
        type=int,
        default=50,
        help="评估 episode 数",
    )
    
    parser.add_argument(
        "--max_steps",
        type=int,
        default=1000,
        help="每个 episode 最大步数",
    )
    
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="随机种子",
    )
    
    # 输出
    parser.add_argument(
        "--output_dir",
        type=str,
        default="evaluation_results/classical",
        help="输出目录",
    )
    
    parser.add_argument(
        "--render",
        action="store_true",
        help="渲染评估过程",
    )
    
    args = parser.parse_args()
    
    # 环境配置
    env_config = {
        'terrain_type': args.terrain_type,
    }
    
    # 控制器配置
    controller_config = {
        'target_clearance': args.target_clearance,
    }
    
    if args.compare_all:
        # 对比所有控制器
        controllers = {
            'LOS-PID': create_los_pid_controller(controller_config),
            'SMC': create_terrain_following_smc(controller_config),
            'Adaptive-SMC': create_terrain_following_smc({
                **controller_config,
                'use_adaptive': True,
            }),
        }
        
        compare_controllers(
            env_config=env_config,
            controllers=controllers,
            num_episodes=args.num_episodes,
            output_dir=args.output_dir,
        )
    
    else:
        # 评估单个控制器
        if args.controller == "los_pid":
            controller = create_los_pid_controller(controller_config)
        elif args.controller == "smc":
            controller = create_terrain_following_smc(controller_config)
        elif args.controller == "adaptive_smc":
            controller = create_terrain_following_smc({
                **controller_config,
                'use_adaptive': True,
            })
        
        evaluator = ClassicalControlEvaluator(env_config=env_config)
        
        results, summary = evaluator.evaluate_controller(
            controller,
            num_episodes=args.num_episodes,
            max_steps=args.max_steps,
            render=args.render,
            seed=args.seed,
        )
        
        evaluator.close()
        
        # 保存结果
        os.makedirs(args.output_dir, exist_ok=True)
        
        # 打印汇总
        print("\n" + "=" * 60)
        print(f"评估结果: {summary.controller_type}")
        print("=" * 60)
        print(f"  Episodes: {summary.num_episodes}")
        print(f"  地形类型: {summary.terrain_type}")
        print(f"  平均奖励: {summary.mean_reward:.2f} ± {summary.std_reward:.2f}")
        print(f"  成功率: {summary.success_rate:.2%}")
        print(f"  碰撞率: {summary.collision_rate:.2%}")
        print(f"  平均最小离底高度: {summary.mean_min_clearance:.2f} m")
        print(f"  约束违反率: {summary.constraint_violation_rate:.2%}")
        print(f"  平均横向误差: {summary.mean_cte:.3f} m")
        print(f"  平均路径进度: {summary.mean_path_progress:.2%}")
        print(f"  平均控制量: {summary.mean_control_effort:.3f}")
        
        # 保存 JSON
        result_path = os.path.join(
            args.output_dir,
            f"{args.controller}_{args.terrain_type}_results.json"
        )
        with open(result_path, 'w') as f:
            json.dump({
                'summary': asdict(summary),
                'episodes': [asdict(r) for r in results],
            }, f, indent=2)
        
        print(f"\n结果已保存至: {result_path}")


if __name__ == "__main__":
    main()
