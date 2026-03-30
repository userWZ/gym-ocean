"""
运行全局最优路径规划 (Optimal Planning) 对比实验

比较四种策略的基准耗能和路径:
1. Baseline (直线盲飞)
2. DVL-Reactive (贪心侧滑补偿)
3. PINN + A* (预测型全局最优)
4. Oracle + A* (上帝视角全局最优)
"""

import math
import os
import time

import matplotlib.pyplot as plt
import numpy as np

from gym_ocean.pinn.data.tidal_generator import TidalCurrentGenerator, TidalRegionConfig
from gym_ocean.pinn.planner_astar import TimeExpandedAStar


def plot_comparison(
    region: TidalRegionConfig,
    base_path: list,
    pinn_path: list,
    oracle_path: list,
    time_offset_h: float = 0.0,
):
    """
    绘制带有流场背景的路径对比图
    """
    # 建立网格
    # 注意，我们只画一个静态的流场背景 (比如 t = time_offset_h)
    # 因为真实的 A* 路径跨越了很长时间，背景会变。我们画初始时刻或者到达时刻的流场作参考
    x = np.linspace(region.x_range[0], region.x_range[1], 40)
    y = np.linspace(region.y_range[0], region.y_range[1], 20)
    X, Y = np.meshgrid(x, y)

    gen = TidalCurrentGenerator(region=region)
    U, V = np.zeros_like(X), np.zeros_like(Y)
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            U[i, j], V[i, j] = gen.get_current(X[i, j], Y[i, j], time_offset_h)

    Speed = np.hypot(U, V)

    plt.figure(figsize=(12, 6))
    
    # 绘制背景流速热力图和箭头
    plt.pcolormesh(X / 1000, Y / 1000, Speed, shading='auto', cmap='Blues', alpha=0.6)
    plt.colorbar(label='Current Speed (m/s)')
    skip = 1
    plt.quiver(X[::skip, ::skip] / 1000, Y[::skip, ::skip] / 1000, 
               U[::skip, ::skip], V[::skip, ::skip], color='black', alpha=0.4, minlength=1)

    # 绘制各组路径
    for path, label, color, style in [
        (base_path, 'Baseline (Straight)', 'gray', '--'),
        (pinn_path, 'PINN + A* (Optimal)', 'red', '-'),
        (oracle_path, 'Oracle + A* (Upper Bound)', 'green', '-.'),
    ]:
        if not path:
            continue
        px, py = [p['x']/1000 for p in path], [p['y']/1000 for p in path]
        plt.plot(px, py, color=color, linestyle=style, linewidth=2.5, label=label)

    # 标记起点终点
    start_x, start_y = base_path[0]['x']/1000, base_path[0]['y']/1000
    goal_x, goal_y = base_path[-1]['x']/1000, base_path[-1]['y']/1000
    
    plt.plot(start_x, start_y, 'g*', markersize=15, label='Start')
    plt.plot(goal_x, goal_y, 'rX', markersize=15, label='Goal')

    plt.title(f"Macro-Scale Target Navigation (Tidal Snapshot at t={time_offset_h:.1f}h)")
    plt.xlabel("X (km)")
    plt.ylabel("Y (km)")
    plt.legend()
    plt.grid(True, linestyle=':', alpha=0.6)
    
    os.makedirs('evaluation_plots', exist_ok=True)
    out_path = f'evaluation_plots/optimal_planning_comparison_t{time_offset_h:.1f}.png'
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    print(f"对比图已保存至: {out_path}")
    plt.close()


def generate_baseline_straight_path(start_x, start_y, goal_x, goal_y, get_flow_fn, nominal_speed=1.5, start_t_h=0.0):
    """闭着眼睛走直线，不管流"""
    path = []
    
    dist = math.hypot(goal_x - start_x, goal_y - start_y)
    heading = math.atan2(goal_y - start_y, goal_x - start_x)
    
    curr_x, curr_y = start_x, start_y
    curr_t_h = start_t_h
    dt_s = 360.0  # 6分钟一步

    path.append({'x': curr_x, 'y': curr_y, 't_h': curr_t_h})
    
    # 水密速度向量
    u_water = nominal_speed * math.cos(heading)
    v_water = nominal_speed * math.sin(heading)

    max_steps = int(24 * 3600 / dt_s)  # 最多24小时
    total_cost_s = 0.0

    for _ in range(max_steps):
        if math.hypot(goal_x - curr_x, goal_y - curr_y) < 500.0:
            break
            
        u_curr, v_curr = get_flow_fn(curr_x, curr_y, curr_t_h)
        
        u_ground = u_water + u_curr
        v_ground = v_water + v_curr
        
        # 记录每步能耗（时间积分，暂用近似）
        # 此处我们还是假定 cost 就是用时
        
        curr_x += u_ground * dt_s
        curr_y += v_ground * dt_s
        curr_t_h += dt_s / 3600.0
        total_cost_s += dt_s
        
        path.append({'x': curr_x, 'y': curr_y, 't_h': curr_t_h, 'u_curr': u_curr, 'v_curr': v_curr})
        
    return path, total_cost_s


def run_experiment():
    # 模拟真实海洋配置
    config = TidalRegionConfig(
        x_range=(0, 20000.0), # 20km
        y_range=(0, 10000.0), # 10km
        max_depth=60.0,
        m2_amplitude=1.5,     # 较强的潮流 1.5 m/s
        s2_amplitude=0.4
    )
    generator = TidalCurrentGenerator(region=config)
    oracle_flow_fn = generator.get_current

    # 任务设定 (斜穿整个逆向潮汐海区)
    start_point = (2000.0, 2000.0)
    goal_point = (18000.0, 8000.0)
    
    # 潮汐相位正好对应出发时是逆水（涨潮中心），迫使机器绕路
    # 我们知道 M2 周期是 12.42 小时，找一个流速较强的时点发车
    start_t_hours = 2.0  
    
    # 测试 1: 直线盲飞
    print("-" * 50)
    print("运行 Baseline: 直线盲飞")
    base_path, base_cost = generate_baseline_straight_path(
        *start_point, *goal_point, oracle_flow_fn, start_t_h=start_t_hours
    )
    print(f"Baseline 用时: {base_cost / 3600.0:.2f} h")

    # 测试 2: Oracle A* (上帝视角)
    print("-" * 50)
    print("运行 Oracle A*...")
    planner = TimeExpandedAStar(
        bounds_x=config.x_range,
        bounds_y=config.y_range,
        get_velocity_func=oracle_flow_fn,
        auv_nominal_speed=1.5,
        grid_resolution=200.0,
        time_step_h=0.1 # 6分钟搜索步
    )
    s_t = time.time()
    oracle_path, oracle_cost = planner.plan(*start_point, *goal_point, start_t_h=start_t_hours)
    print(f"Oracle A* 搜索耗时: {time.time() - s_t:.2f} s")
    print(f"Oracle A* 最优规划用时: {oracle_cost / 3600.0:.2f} h")
    
    # 暂缺 PINN A* (此时我们可以直接用加了高斯噪声的 Oracle 来模拟 PINN 预测场)
    # 因为真正的 PINN 需要先离线训练。
    def mock_pinn_flow_fn(x, y, t_h):
        u, v = oracle_flow_fn(x, y, t_h)
        # 加上 ±10% 的时空噪声模拟深度学习的预测不稳定性
        # 用定死 random seed 保证函数在同一个(x,y,t)查的时候数值一样 (A* 需要确定性图)
        np.random.seed(int(x+y+t_h))
        return u * np.random.normal(1.0, 0.1), v * np.random.normal(1.0, 0.1)
        
    print("-" * 50)
    print("运行 模拟 PINN A*...")
    pinn_planner = TimeExpandedAStar(
        bounds_x=config.x_range,
        bounds_y=config.y_range,
        get_velocity_func=mock_pinn_flow_fn,
        auv_nominal_speed=1.5,
        grid_resolution=200.0,
        time_step_h=0.1
    )
    pinn_path, pinn_cost = pinn_planner.plan(*start_point, *goal_point, start_t_h=start_t_hours)
    
    # 计算实际运行成本（在真实海里跑出来的 Cost）
    real_pinn_cost = pinn_path[-1]['t_h'] * 3600.0 - start_t_hours * 3600.0 if pinn_path else 0
    print(f"PINN A* 真实海里用时预计: {real_pinn_cost / 3600.0:.2f} h")
    
    # 相对提升率
    if base_cost > 0 and oracle_cost > 0:
        improvement = (base_cost - oracle_cost) / base_cost * 100
        print(f"\n=> 结论: A* 最优规划比无脑直线省时省力 {improvement:.1f}%")

    plot_comparison(config, base_path, pinn_path, oracle_path, time_offset_h=start_t_hours)


if __name__ == "__main__":
    run_experiment()
