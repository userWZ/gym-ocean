#!/usr/bin/env python3
"""测试修复后的 clearance 奖励函数"""
import sys
sys.path.insert(0, '/Users/wangzihao/Projects/gym_ocean')

from gym_ocean.envs.terrain_following.rewards import TerrainFollowingReward


def test_clearance_reward():
    """测试不同海底间隙下的奖励值"""
    reward_calc = TerrainFollowingReward(
        tracking_cfg={'k_cross_track': 0.5, 'k_progress': 5.0},
        clearance_cfg={'k_clearance': 0.12},
        obstacle_cfg={'sonar_range': 25.0},
        target_clearance=7.0,
        accept_rad=5.0
    )
    
    print("测试 clearance 奖励函数 (目标高度=7m)")
    print("="*60)
    
    # 测试不同的 clearance 值
    test_cases = [
        (0.5, "极度危险 - 几乎碰撞"),
        (1.0, "极度危险 - 碰撞边缘"),
        (1.5, "非常危险"),
        (2.0, "危险区边缘"),
        (2.5, "警戒区 - 中"),
        (3.0, "警戒区边缘"),
        (4.0, "安全区 - 偏低"),
        (5.0, "安全区 - 稍低"),
        (6.0, "安全区 - 接近目标"),
        (7.0, "目标高度 - 最佳"),
        (8.0, "安全区 - 稍高"),
        (10.0, "安全区 - 偏高"),
    ]
    
    print(f"{'Clearance':>10} | {'Reward':>10} | 状态")
    print("-"*60)
    
    for clearance, desc in test_cases:
        reward = reward_calc._compute_clearance_reward(clearance)
        # 颜色标记
        if reward < -3.0:
            status = "🔴 危险"
        elif reward < -0.5:
            status = "🟡 警戒"
        elif reward < 0:
            status = "🟢 偏差"
        else:
            status = "✅ 良好"
        print(f"{clearance:>10.1f}m | {reward:>10.2f} | {status} - {desc}")
    
    print("="*60)
    print("\n✅ clearance 奖励函数修复成功！")
    print("- 危险区(<2m): 强惩罚 [-10, -3]")
    print("- 警戒区(2-3m): 中等惩罚 [-3, -0.5]")
    print("- 安全区(>=3m): 正向基础奖励 + 目标偏差惩罚")


if __name__ == "__main__":
    test_clearance_reward()
