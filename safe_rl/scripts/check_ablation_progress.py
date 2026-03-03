#!/usr/bin/env python3
"""消融研究进度检查脚本 - 快速检查训练进度和初步结果"""

import json
from pathlib import Path
from datetime import datetime


REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "safe_rl" / "results"

def check_progress():
    """检查所有消融任务的进度"""
    
    ablations = {
        "E6a_ablation_no_predictive": "Remove Predictive Cost",
        "E6b_ablation_no_dual_critic": "Remove Dual-Critic",
        "E6c_ablation_fixed_clearance": "Fixed Safety Clearance",
        "E6d_ablation_no_gradient": "No Gradient Awareness",
    }
    
    print("\n" + "="*70)
    print(f"  TP-SPO Ablation Studies Progress - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*70)
    
    for exp_name, description in ablations.items():
        log_path = RESULTS_DIR / f"{exp_name}.log"
        result_dir = RESULTS_DIR / exp_name
        
        print(f"\n📊 {exp_name} ({description})")
        print("-" * 70)
        
        # 检查日志文件
        if not log_path.exists():
            print(f"   ⏳ Not started yet")
            continue
        
        log_content = log_path.read_text(encoding="utf-8", errors="ignore")
        lines = log_content.split('\n')
        
        # 检查是否完成
        if "✓ Training completed!" in log_content or "Training for" in log_content and "Logging" in log_content:
            # 尝试提取最后的训练信息
            
            # 找到最后出现的 "Logging" 行
            logging_lines = [l for l in lines if "Logging" in l and "steps" in l]
            if logging_lines:
                print(f"   ✅ Training in progress or completed")
                print(f"   {logging_lines[-1]}")
            else:
                print(f"   ⏳ Training in progress...")
        
        # 检查是否有错误
        if "Traceback" in log_content or "Error" in log_content:
            print(f"   ❌ ERROR detected")
            error_lines = [l for l in lines if "Error" in l or "error" in l]
            if error_lines:
                print(f"   {error_lines[-1][:70]}")
        
        # 检查最终模型是否已保存
        if (result_dir / "final_model.zip").exists():
            print(f"   ✅ Final model saved")
            # 检查是否有评估结果
            eval_path = result_dir / "eval_20eps.json"
            if eval_path.exists():
                eval_data = json.loads(eval_path.read_text(encoding="utf-8"))
                print(f"   📈 Evaluation results:")
                print(f"      Avg Reward: {eval_data.get('avg_reward', 'N/A'):.1f}")
                print(f"      CSR: {eval_data.get('constraint_satisfaction_rate', 0)*100:.2f}%")
                print(f"      Collision Rate: {eval_data.get('collision_rate', 0)*100:.2f}%")
    
    print("\n" + "="*70)
    print("💡 Tips:")
    print("   - All ablations should complete in ~6 minutes each")
    print("   - Check individual logs: tail -f safe_rl/results/E6X_ablation_*.log")
    print("   - Run evaluation after training: python safe_rl/evaluate.py --model <path>")
    print("="*70 + "\n")

if __name__ == "__main__":
    check_progress()
