"""
运行所有任务可视化 Demo

依次运行所有任务的 PyVista 3D 可视化演示。
"""

import sys
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))


def run_demo(name: str, module_name: str):
    """运行单个 demo。"""
    print()
    print("╔" + "=" * 58 + "╗")
    print(f"║  {name:^54}  ║")
    print("╚" + "=" * 58 + "╝")
    print()
    
    try:
        module = __import__(module_name)
        module.main()
        return True
    except Exception as e:
        print(f"✗ Error running {name}: {e}")
        return False


def main():
    print()
    print("╔" + "=" * 58 + "╗")
    print("║" + " " * 15 + "Task Visualization Demos" + " " * 19 + "║")
    print("╚" + "=" * 58 + "╝")
    print()
    print("This script runs visualization demos for all tasks.")
    print("Screenshots will be saved to: examples/task_demos/output/")
    print()
    
    # 创建输出目录
    output_dir = Path(__file__).parent / "output"
    output_dir.mkdir(exist_ok=True)
    
    demos = [
        ("PathFollowing Task", "path_following_demo"),
        ("Hover Task", "hover_demo"),
        ("Docking Task", "docking_demo"),
        ("DataCollection Task", "data_collection_demo"),
        ("TrajectoryTracking Task", "trajectory_tracking_demo"),
    ]
    
    results = {}
    for name, module_name in demos:
        try:
            input(f"Press Enter to run {name} demo...")
        except EOFError:
            pass
        results[name] = run_demo(name, module_name)
    
    # 汇总
    print()
    print("=" * 60)
    print("Summary")
    print("=" * 60)
    for name, success in results.items():
        status = "✓" if success else "✗"
        print(f"  {status} {name}")
    
    print()
    print(f"Screenshots saved to: {output_dir}")
    print()


if __name__ == "__main__":
    main()
