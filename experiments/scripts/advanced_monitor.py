#!/usr/bin/env python3
"""
Advanced Monitoring System for Safe RL Experiments
高级监控系统：GPU、内存、训练进度实时监控
"""

import psutil
import time
import os
import glob
import pandas as pd
from datetime import datetime
import json

try:
    import GPUtil
    GPU_AVAILABLE = True
except ImportError:
    GPU_AVAILABLE = False
    print("⚠️  GPUtil not installed. GPU monitoring disabled.")
    print("   Install with: pip install gputil")


class ExperimentMonitor:
    """实验监控器"""

    def __init__(self, results_dir='experiments/safe_rl/results/exp1_*'):
        self.results_dir = results_dir
        self.log_file = f'monitor_log_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
        self.monitoring_data = []

    def get_system_stats(self):
        """获取系统资源使用情况"""
        stats = {
            'timestamp': datetime.now().isoformat(),
            'cpu_percent': psutil.cpu_percent(interval=1),
            'memory_percent': psutil.virtual_memory().percent,
            'memory_available_gb': psutil.virtual_memory().available / (1024**3),
            'disk_percent': psutil.disk_usage('/').percent,
        }

        # GPU信息
        if GPU_AVAILABLE:
            try:
                gpus = GPUtil.getGPUs()
                if gpus:
                    gpu = gpus[0]
                    stats['gpu_utilization'] = gpu.load * 100
                    stats['gpu_memory_used_gb'] = gpu.memoryUsed / 1024
                    stats['gpu_memory_total_gb'] = gpu.memoryTotal / 1024
                    stats['gpu_temperature'] = gpu.temperature
            except:
                pass

        return stats

    def get_training_stats(self):
        """获取训练进度统计"""
        progress_files = glob.glob(os.path.join(self.results_dir, '**/progress.csv'), recursive=True)

        experiments = []
        for pf in progress_files:
            try:
                df = pd.read_csv(pf)
                if len(df) > 0:
                    last_row = df.iloc[-1]
                    exp_name = os.path.basename(os.path.dirname(pf))
                    experiments.append({
                        'name': exp_name,
                        'steps': int(last_row['step']),
                        'lambda': float(last_row.get('train/lagrangian_multiplier', 0)),
                        'cost': float(last_row.get('train/mean_episode_cost', 0)),
                    })
            except Exception as e:
                continue

        # 统计完成的实验
        completed_models = glob.glob(os.path.join(self.results_dir, '**/final_model.pt'), recursive=True)

        return {
            'total_experiments': len(progress_files),
            'completed': len(completed_models),
            'running': len(experiments),
            'experiments': experiments,
        }

    def get_process_stats(self):
        """获取训练进程信息"""
        processes = []
        for proc in psutil.process_iter(['pid', 'name', 'cmdline', 'cpu_percent', 'memory_percent']):
            try:
                if 'train.py' in ' '.join(proc.info['cmdline'] or []):
                    processes.append({
                        'pid': proc.info['pid'],
                        'cpu_percent': proc.info['cpu_percent'],
                        'memory_percent': proc.info['memory_percent'],
                    })
            except:
                continue
        return processes

    def generate_report(self, save=True):
        """生成监控报告"""
        system = self.get_system_stats()
        training = self.get_training_stats()
        processes = self.get_process_stats()

        report = {
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'system': system,
            'training': training,
            'processes': processes,
        }

        if save:
            self.monitoring_data.append(report)
            with open(self.log_file, 'w') as f:
                json.dump(self.monitoring_data, f, indent=2)

        return report

    def print_report(self):
        """打印报告到终端"""
        report = self.generate_report()

        print("=" * 70)
        print(f"🔍 Experiment Monitor - {report['timestamp']}")
        print("=" * 70)

        # 系统资源
        print("\n📊 System Resources:")
        print(f"  CPU:    {report['system']['cpu_percent']:.1f}%")
        print(f"  Memory: {report['system']['memory_percent']:.1f}% "
              f"({report['system']['memory_available_gb']:.1f} GB available)")
        print(f"  Disk:   {report['system']['disk_percent']:.1f}%")

        if 'gpu_utilization' in report['system']:
            print(f"  GPU:    {report['system']['gpu_utilization']:.1f}% "
                  f"({report['system']['gpu_memory_used_gb']:.1f}/"
                  f"{report['system']['gpu_memory_total_gb']:.1f} GB, "
                  f"{report['system']['gpu_temperature']:.0f}°C)")

        # 训练进度
        print(f"\n🚀 Training Progress:")
        print(f"  Total Experiments: {report['training']['total_experiments']}")
        print(f"  Completed:         {report['training']['completed']}")
        print(f"  Running:           {report['training']['running']}")

        if report['training']['experiments']:
            print("\n  Active Experiments:")
            for exp in report['training']['experiments']:
                print(f"    • {exp['name']}: {exp['steps']:,} steps, "
                      f"λ={exp['lambda']:.2f}, cost={exp['cost']:.1f}")

        # 进程信息
        if report['processes']:
            print(f"\n💻 Training Processes: {len(report['processes'])}")
            for proc in report['processes']:
                print(f"  PID {proc['pid']}: CPU={proc['cpu_percent']:.1f}%, "
                      f"Memory={proc['memory_percent']:.1f}%")

        print("=" * 70)

    def monitor_loop(self, interval=60, duration=None):
        """持续监控循环"""
        print(f"🔄 Starting monitoring (interval: {interval}s)")
        if duration:
            print(f"   Duration: {duration}s")

        start_time = time.time()
        try:
            while True:
                self.print_report()

                if duration and (time.time() - start_time) >= duration:
                    break

                time.sleep(interval)

        except KeyboardInterrupt:
            print("\n⏹️  Monitoring stopped by user")

        print(f"\n📁 Monitoring data saved to: {self.log_file}")


def main():
    import argparse

    parser = argparse.ArgumentParser(description='Advanced Experiment Monitoring')
    parser.add_argument('--interval', type=int, default=60,
                        help='Monitoring interval in seconds (default: 60)')
    parser.add_argument('--duration', type=int, default=None,
                        help='Total monitoring duration in seconds (default: infinite)')
    parser.add_argument('--once', action='store_true',
                        help='Run once and exit')
    parser.add_argument('--results-dir', default='experiments/safe_rl/results/exp1_*',
                        help='Results directory pattern')

    args = parser.parse_args()

    monitor = ExperimentMonitor(results_dir=args.results_dir)

    if args.once:
        monitor.print_report()
    else:
        monitor.monitor_loop(interval=args.interval, duration=args.duration)


if __name__ == "__main__":
    main()
