
import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
import gym_ocean
import yaml

def evaluate_model(model_path, scenario_name, n_episodes=5):
    print(f"Evaluating model: {os.path.basename(os.path.dirname(model_path))}")
    print(f"Scenario: {scenario_name}")
    
    # Load config to get environment settings if needed
    # For now, just rely on gym.make loading the scenario
    
    env = gym_ocean.make(scenario_name)
    model = PPO.load(model_path)
    
    rewards = []
    lengths = []
    successes = []
    
    for i in range(n_episodes):
        obs, _ = env.reset()
        done = False
        truncated = False
        episode_reward = 0
        steps = 0
        
        while not (done or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, truncated, info = env.step(action)
            episode_reward += reward
            steps += 1
            
        rewards.append(episode_reward)
        lengths.append(steps)
        successes.append(info.get('is_success', False))
        
    env.close()
    
    return {
        'mean_reward': np.mean(rewards),
        'std_reward': np.std(rewards),
        'mean_length': np.mean(lengths),
        'success_rate': np.mean(successes),
        'rewards': rewards
    }

def main():
    # Define models and scenarios
    stages = [
        {
            'name': 'Stage 1 (Basic)',
            'path': 'baselines/results/terrain_following/curriculum/stage1_basic_ppo_20260113_163002/best_model.zip',
            'scenario': 'terrain_following/curriculum/stage1_basic'
        },
        {
            'name': 'Stage 2 (Slope)',
            'path': 'baselines/results/terrain_following/curriculum/stage2_slope_ppo_20260113_164344/best_model.zip',
            'scenario': 'terrain_following/curriculum/stage2_slope'
        },
        {
            'name': 'Stage 3 (Rocky)',
            'path': 'baselines/results/terrain_following/curriculum/stage3_rocky_ppo_20260113_164836/best_model.zip',
            'scenario': 'terrain_following/curriculum/stage3_rocky'
        },
        {
            'name': 'Stage 4 (Obstacles)',
            'path': 'baselines/results/terrain_following/curriculum/stage4_obstacles_ppo_20260113_165513/best_model.zip',
            'scenario': 'terrain_following/curriculum/stage4_obstacles'
        },
        {
            'name': 'Stage 5 (Full)',
            'path': 'baselines/results/terrain_following/curriculum/stage5_full_ppo_20260113_170113/best_model.zip',
            'scenario': 'terrain_following/curriculum/stage5_full'
        }
    ]
    
    results = []
    
    # Evaluate each stage's model on its own scenario
    print("=== Evaluating each model on its own training scenario ===")
    for stage in stages:
        if not os.path.exists(stage['path']):
            print(f"Warning: Model not found at {stage['path']}")
            continue
            
        metrics = evaluate_model(stage['path'], stage['scenario'], n_episodes=5)
        results.append({
            'Stage': stage['name'],
            'Scenario': 'Own',
            'Mean Reward': metrics['mean_reward'],
            'Std Reward': metrics['std_reward'],
            'Success Rate': metrics['success_rate']
        })
        print(f"  Result: {metrics['mean_reward']:.2f} +/- {metrics['std_reward']:.2f} (Success: {metrics['success_rate']:.1%})\n")

    # Evaluate all models on the FULL scenario
    print("=== Evaluating all models on Stage 5 (Full) scenario ===")
    full_results = []
    for stage in stages:
        if not os.path.exists(stage['path']):
            continue
            
        metrics = evaluate_model(stage['path'], 'terrain_following/curriculum/stage5_full', n_episodes=5)
        full_results.append({
            'Stage': stage['name'],
            'Scenario': 'Full',
            'Mean Reward': metrics['mean_reward'],
            'Std Reward': metrics['std_reward'],
            'Success Rate': metrics['success_rate']
        })
        print(f"  Result: {metrics['mean_reward']:.2f} +/- {metrics['std_reward']:.2f} (Success: {metrics['success_rate']:.1%})\n")
    
    # Create DataFrame and display
    df_own = pd.DataFrame(results)
    df_full = pd.DataFrame(full_results)
    
    print("\n\n=== Summary Table: Performance on Own Stage ===")
    print(df_own.to_markdown())
    
    print("\n\n=== Summary Table: Performance on Full Stage ===")
    print(df_full.to_markdown())

if __name__ == "__main__":
    main()
