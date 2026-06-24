"""
Rendering demonstration for gym-ocean environments.

This script demonstrates:
1. Creating environment with different render modes
2. Using 'human' mode for real-time visualization
3. Using 'rgb_array' mode for video recording
4. Collecting frames and creating videos
"""

import numpy as np
import os


def has_display():
    """检查当前进程是否可打开交互式渲染窗口。"""
    return bool(os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY'))


def demo_no_render():
    """Demo: Running without rendering (fastest)."""
    print("=" * 60)
    print("Demo 1: No Rendering (Fastest for Training)")
    print("=" * 60)

    try:
        from gym_ocean import PathFollowingEnv

        # 创建环境时不指定 render_mode
        env = PathFollowingEnv(render_mode=None)

        print(f"环境: PathFollowingEnv")
        print(f"渲染模式: None (无渲染)")

        obs, info = env.reset(seed=42)

        total_reward = 0
        for step in range(100):
            action = env.action_space.sample()
            obs, reward, done, truncated, info = env.step(action)
            total_reward += reward

            if done or truncated:
                break

        print(f"运行了 {step + 1} 步, 总奖励: {total_reward:.2f}")
        env.close()
        print("✓ 通过")
        return True

    except Exception as e:
        print(f"失败: {e}")
        return False


def demo_human_render():
    """Demo: Real-time visualization with human mode."""
    print("\n" + "=" * 60)
    print("Demo 2: Human Render Mode (Real-time Display)")
    print("=" * 60)

    try:
        from gym_ocean import PathFollowingEnv

        if not has_display():
            print("当前环境没有 DISPLAY，跳过交互窗口测试。")
            print("✓ 跳过")
            return True

        # 使用 human 渲染模式
        env = PathFollowingEnv(render_mode='human')

        print(f"环境: PathFollowingEnv")
        print(f"渲染模式: human")
        print("应该会打开一个实时显示窗口...")

        obs, info = env.reset(seed=42)

        total_reward = 0
        for step in range(10):  # 减少步数用于演示
            action = env.action_space.sample()
            obs, reward, done, truncated, info = env.step(action)
            total_reward += reward

            # 渲染到显示窗口
            env.render()

            if done or truncated:
                break

        print(f"运行了 {step + 1} 步, 总奖励: {total_reward:.2f}")
        env.close()
        print("✓ 通过")
        return True

    except Exception as e:
        print(f"失败: {e}")
        if 'display' in str(e).lower() or 'Tk' in str(e):
            print("(这在无头服务器上是正常的)")
        return False


def demo_rgb_array_render():
    """Demo: Collecting frames for video recording."""
    print("\n" + "=" * 60)
    print("Demo 3: RGB Array Mode (Video Recording)")
    print("=" * 60)

    try:
        from gym_ocean import PathFollowingEnv

        # 使用 rgb_array 渲染模式
        env = PathFollowingEnv(render_mode='rgb_array')

        print(f"环境: PathFollowingEnv")
        print(f"渲染模式: rgb_array")

        obs, info = env.reset(seed=42)

        frames = []
        total_reward = 0

        for step in range(30):
            action = env.action_space.sample()
            obs, reward, done, truncated, info = env.step(action)
            total_reward += reward

            # 获取帧为 numpy 数组
            frame = env.render()
            if frame is not None:
                frames.append(frame)

            if done or truncated:
                break

        print(f"运行了 {step + 1} 步, 总奖励: {total_reward:.2f}")
        print(f"收集了 {len(frames)} 帧")

        if frames:
            print(f"帧尺寸: {frames[0].shape}")
            print(f"帧类型: {frames[0].dtype}")

        env.close()
        print("✓ 通过")
        return True, frames

    except Exception as e:
        print(f"失败: {e}")
        return False, []


def demo_save_video(frames, filename=None):
    """Demo: Save collected frames as video."""
    print("\n" + "=" * 60)
    print("Demo 4: Saving Video")
    print("=" * 60)

    if filename is None:
        from pathlib import Path
        filename = str(Path(__file__).parent / "output" / "auv_demo.mp4")

    if not frames:
        print("没有帧可保存")
        return False

    try:
        import imageio
        from pathlib import Path
        
        # 确保输出目录存在
        Path(filename).parent.mkdir(exist_ok=True)

        print(f"保存 {len(frames)} 帧到 {filename}...")
        imageio.mimsave(filename, frames, fps=10)
        print(f"视频保存成功!")
        print("✓ 通过")
        return True

    except ImportError:
        print("imageio 未安装。使用: pip install imageio[ffmpeg]")
        return False
    except Exception as e:
        print(f"保存视频失败: {e}")
        return False


def demo_pyvista_render():
    """Demo: PyVista 3D rendering."""
    print("\n" + "=" * 60)
    print("Demo 5: PyVista 3D Rendering")
    print("=" * 60)

    try:
        from gym_ocean import PathFollowingEnv
        from pathlib import Path

        render_mode = 'pyvista' if has_display() else 'pyvista_rgb'
        if render_mode == 'pyvista_rgb':
            print("当前环境没有 DISPLAY，使用 pyvista_rgb 进行 off-screen 渲染。")

        # 使用 PyVista 渲染模式
        env = PathFollowingEnv(render_mode=render_mode)

        print(f"环境: PathFollowingEnv")
        print(f"渲染模式: {render_mode}")

        obs, info = env.reset(seed=42)

        # 渲染初始状态
        frame = env.render()

        # 保存截图
        output_dir = Path(__file__).parent / "output"
        output_dir.mkdir(exist_ok=True)
        screenshot_path = output_dir / 'pyvista_screenshot.png'
        
        if env.renderer and hasattr(env.renderer, 'plotter') and env.renderer.plotter is not None:
            env.renderer.plotter.screenshot(str(screenshot_path))
            print(f"截图保存到: {screenshot_path}")
        elif frame is not None:
            import imageio
            imageio.imwrite(screenshot_path, frame)
            print(f"截图保存到: {screenshot_path}")

        # 运行几步
        for step in range(10):
            action = env.action_space.sample()
            obs, reward, done, truncated, info = env.step(action)
            if step % 5 == 0:
                env.render()
            if done or truncated:
                break

        env.close()
        print("✓ 通过")
        return True

    except Exception as e:
        print(f"失败: {e}")
        return False


def main():
    """Run all rendering demos."""
    print("\n" + "=" * 60)
    print("Gym-Ocean 渲染模式演示")
    print("=" * 60)

    results = []

    # Demo 1: 无渲染
    results.append(("无渲染", demo_no_render()))

    # Demo 2: Human 模式
    results.append(("Human 模式", demo_human_render()))

    # Demo 3: RGB array 模式
    success, frames = demo_rgb_array_render()
    results.append(("RGB Array 模式", success))

    # Demo 4: 保存视频
    if success and frames:
        results.append(("保存视频", demo_save_video(frames)))

    # Demo 5: PyVista 渲染
    results.append(("PyVista 渲染", demo_pyvista_render()))

    print("\n" + "=" * 60)
    print("渲染演示总结")
    print("=" * 60)
    
    for name, passed in results:
        status = "✓" if passed else "✗"
        print(f"  {status} {name}")

    print("\n" + "=" * 60)
    print("✓ 渲染演示完成!")
    print("=" * 60)


if __name__ == "__main__":
    main()
