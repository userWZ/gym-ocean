#!/usr/bin/env python3
"""
前视声纳 (FLS) 可视化演示

展示在带障碍物和地形的海洋环境中，FLS 的 3D 射线和探测点渲染效果。
包括 matplotlib 的静态展示和 pyvista 的 3D 渲染。
"""

import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import numpy as np
import gymnasium as gym
import dataclasses

import gym_ocean
from gym_ocean.envs import PathFollowingEnv
from gym_ocean.config import (
    CurrentConfig,
    BoundsConfig,
    ObstacleConfig,
    Config,
    EnvironsConfig
)
from gym_ocean.config._core.task_config import PathFollowingTaskConfig, PathConfig
from gym_ocean.envs.components.obstacles.models import MovementPattern
from gym_ocean.envs.components.observation.forward_looking_sonar import FLSConfig
from gym_ocean.visualization.renderers.pyvista_renderer import PyVistaRenderer
from gym_ocean.visualization.renderers.matplotlib_renderer import AUVVisualizer
from gym_ocean.environment.terrain import TerrainPreset

def setup_environment(render_mode="pyvista"):
    """创建包含地形、洋流和障碍物的测试环境"""
    print(">>> 正在配置海洋环境...")
    
    # 构建复杂的测试地形
    terrain = TerrainPreset.complex()
    
    # 在水流中加上旋涡增加可视效果
    ocean_config = CurrentConfig(
        mean_current={'mag': 0.2, 'dir': 45.0},
        eddy_field={
            'turbulent_intensity': 0.1,
            'n_eddies': 3,
            'eddy_radius_range': [10.0, 30.0],
            'eddy_intensity_range': [0.2, 0.5]
        }
    )
    
    # 增加静态和漂流的障碍物测试 FLS 探测
    obstacles_config = ObstacleConfig(
        preset='custom',
        custom_obstacles=[
            {
                'position': [-180.0, 0.0, -20.0],
                'radius': 5.0,
                'movement_pattern': 'static'
            },
            {
                'position': [-160.0, 15.0, -15.0],
                'radius': 4.0,
                'movement_pattern': 'static'
            },
            {
                'position': [-150.0, -10.0, -45.0],
                'radius': 8.0,
                'movement_pattern': 'current_drift'
            }
        ]
    )
    
    # 配置 FLS
    # 使用 obstacle_avoidance 配置：更宽的水平视角，用于检测前方障碍物
    fls_config = FLSConfig.obstacle_avoidance()
    fls_config.noise_std = 0.0  # 禁用噪声以获得清晰的可视化
    fls_config.max_range = 60.0 # 增加探测距离以涵盖地形
    
    bounds = BoundsConfig(
        x_min=-250, x_max=150,
        y_min=-150, y_max=150,
        z_min=-100, z_max=0
    )

    environs = EnvironsConfig.create(
        current=ocean_config,
        terrain={'preset': 'complex'},
        bounds=bounds
    )
    
    task_cfg = PathFollowingTaskConfig(
        obstacles=obstacles_config,
        path=PathConfig(
            waypoints=[
                [-200.0, 0.0, -20.0],
                [100.0, 0.0, -20.0]
            ]
        ),
        waypoint_acceptance=5.0
    )
    
    config_obj = Config(
        task='path_following',
        env=environs,
        task_config=task_cfg,
        fls=fls_config
    )

    env = gym_ocean.make(config_obj, render_mode=render_mode)
    
    # We still need to manually set the vehicle initial state if required
    # Since config does not hold vehicle initial states directly in the flat Config
    if hasattr(env.unwrapped, 'vehicle'):
        env.unwrapped.vehicle.state[0] = -200.0
        env.unwrapped.vehicle.state[1] = 0.0
        env.unwrapped.vehicle.state[2] = -20.0
    return env

def test_pyvista():
    """测试 PyVista 3D 渲染下的 FLS"""
    print("\n" + "="*50)
    print("Test 1: PyVista 3D FLS Rendering")
    print("="*50)
    
    env = setup_environment(render_mode="pyvista")
    obs, info = env.reset()
    
    # 修改 AUV 倾角，使声纳能够探测到海底
    env.unwrapped.vehicle.state[4] = np.deg2rad(15.0)  # Pitch down 15 degrees
    
    output_dir = os.path.join(os.path.dirname(__file__), 'output')
    os.makedirs(output_dir, exist_ok=True)
    video_path = os.path.join(output_dir, 'fls_demo_pyvista.mp4')
    
    renderer = PyVistaRenderer(
        window_size=(1600, 900),
        off_screen=True,
        show_current=True,
        show_vortex=False,
        video_path=video_path,
        video_fps=15
    )
    
    print(f"录制 50 帧，带有 FLS 波束... 保存至 {video_path}")
    
    # 模拟移动记录
    for i in range(50):
        # 强制更新 FLS 状态再渲染
        renderer.update(env.unwrapped)
        renderer.render(env.unwrapped)
        
        # AUV 向前缓慢移动，并轻微摆头扫瞄
        env.unwrapped.vehicle.state[0] += 1.0  # X += 1
        env.unwrapped.vehicle.state[5] = np.deg2rad(10 * np.sin(i * 0.2)) # Yaw oscillation
        env.unwrapped.fls.scan(
             env.unwrapped.vehicle.position, 
             env.unwrapped.vehicle.attitude, 
             env.unwrapped.terrain, 
             env.unwrapped.obstacles
        )
    
    renderer.close()
    env.close()
    print("✓ PyVista FLS 视频录制成功")

def test_matplotlib():
    """测试 Matplotlib 静态图表下的 FLS"""
    print("\n" + "="*50)
    print("Test 2: Matplotlib Static FLS Rendering")
    print("="*50)
    
    env = setup_environment(render_mode="rgb_array")
    env.reset()
    
    # 俯冲视角，探测海底和障碍物
    env.unwrapped.vehicle.state[4] = np.deg2rad(20.0) 
    env.unwrapped.fls.scan(
         env.unwrapped.vehicle.position, 
         env.unwrapped.vehicle.attitude, 
         env.unwrapped.terrain, 
         env.unwrapped.obstacles
    )
    
    output_dir = os.path.join(os.path.dirname(__file__), 'output')
    os.makedirs(output_dir, exist_ok=True)
    screenshot_path = os.path.join(output_dir, 'fls_demo_matplotlib.png')
    
    visualizer = AUVVisualizer()
    fig = visualizer.plot_initial_state(env.unwrapped, save_path=screenshot_path)
    # plt.show()
    
    env.close()
    print(f"✓ Matplotlib FLS 截图已生成：{screenshot_path}")

if __name__ == "__main__":
    test_matplotlib()
    test_pyvista()
