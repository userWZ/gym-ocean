# Gym-Ocean Rendering Guide

Complete guide to using the rendering system in gym_ocean environments for visualization, debugging, and video recording.

## Table of Contents

- [Overview](#overview)
- [Quick Start](#quick-start)
- [Rendering Modes](#rendering-modes)
- [Usage Examples](#usage-examples)
- [Video Recording](#video-recording)
- [Performance Considerations](#performance-considerations)
- [Troubleshooting](#troubleshooting)
- [API Reference](#api-reference)

## Overview

Gym-ocean implements Gymnasium's standard `render()` API, supporting three rendering modes:

| Mode | Description | Use Case | Performance |
|------|-------------|----------|-------------|
| `None` | No rendering | Training | ~1000+ FPS |
| `'human'` | Live matplotlib window | Debugging, demos | ~10-30 FPS |
| `'rgb_array'` | Returns numpy array | Video recording | ~10-30 FPS |

### Display Layout

When rendering is enabled (human or rgb_array mode), a 2x2 grid shows:

```
┌─────────────────────┬─────────────────────┐
│   3D Trajectory     │   Tracking Error    │
│                     │                     │
│  • AUV path         │  • Cross-track      │
│  • Reference path   │  • Heading          │
│  • Obstacles        │                     │
├─────────────────────┼─────────────────────┤
│  Velocity & Control │  Metrics Panel      │
│                     │                     │
│  • Surge (u)        │  • Steps            │
│  • Sway (v)         │  • Reward           │
│  • Heave (w)        │  • Position         │
└─────────────────────┴─────────────────────┘
```

## Quick Start

### Installation

```bash
# Install gym_ocean
pip install -e .

# For video recording (optional)
pip install moviepy
# OR
pip install opencv-python
```

### Basic Example

```python
import gymnasium as gym
import gym_ocean

# Create environment with rendering
env = gym.make('gym_ocean/OceanNavigation-v0', render_mode='human')

# Run episode
obs, info = env.reset()
for _ in range(1000):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    env.render()  # Updates the visualization
    
    if terminated or truncated:
        break

env.close()
```

## Rendering Modes

### 1. No Rendering (Default)

**When to use:** Training, benchmarking

```python
env = gym.make('gym_ocean/OceanNavigation-v0')  # No render_mode specified

# render() does nothing
obs, info = env.reset()
obs, reward, done, truncated, info = env.step(action)
# No need to call render()
```

**Pros:**
- Maximum performance (~1000+ FPS)
- Low memory usage
- No GUI dependencies

**Cons:**
- No visual feedback
- Harder to debug

### 2. Human Mode

**When to use:** Development, debugging, demonstrations

```python
env = gym.make('gym_ocean/OceanNavigation-v0', render_mode='human')

obs, info = env.reset()
for _ in range(1000):
    obs, reward, done, truncated, info = env.step(action)
    env.render()  # Shows matplotlib window
```

**Pros:**
- Real-time visualization
- Interactive (can zoom, pan 3D view)
- See metrics live

**Cons:**
- Slower (~10-30 FPS)
- Requires display (X11, Wayland, etc.)
- Not suitable for headless servers

**Tips:**
- Press Ctrl+C to stop gracefully
- Use `render_fps` parameter to control update rate
- Window updates automatically each render() call

### 3. RGB Array Mode

**When to use:** Video recording, creating animations

```python
env = gym.make('gym_ocean/OceanNavigation-v0', render_mode='rgb_array')

frames = []
obs, info = env.reset()
for _ in range(100):
    obs, reward, done, truncated, info = env.step(action)
    frame = env.render()  # Returns numpy array
    frames.append(frame)

# frames is a list of (height, width, 3) numpy arrays
```

**Pros:**
- Can run headless
- Full control over frames
- Suitable for video creation

**Cons:**
- Memory intensive (each frame ~1-5 MB)
- Slower than no rendering
- Need post-processing for video

## Usage Examples

### Example 1: Training with Periodic Visualization

```python
import gymnasium as gym
import gym_ocean

# Train without rendering for speed
env = gym.make('gym_ocean/OceanNavigation-v0')

for episode in range(1000):
    obs, info = env.reset()
    
    # Every 100 episodes, visualize
    if episode % 100 == 0:
        # Temporarily enable rendering
        eval_env = gym.make('gym_ocean/OceanNavigation-v0', 
                           render_mode='human')
        obs_eval, _ = eval_env.reset()
        
        for _ in range(200):
            action = policy(obs_eval)
            obs_eval, reward, done, truncated, info = eval_env.step(action)
            eval_env.render()
            if done or truncated:
                break
        
        eval_env.close()
    
    # Continue training without rendering
    # ... training code ...

env.close()
```

### Example 2: Side-by-side Comparison

```python
import gymnasium as gym
import gym_ocean

# Compare two policies visually
env = gym.make('gym_ocean/OceanNavigation-v0', render_mode='rgb_array')

policies = [policy_A, policy_B]
all_frames = []

for policy in policies:
    frames = []
    obs, info = env.reset(seed=42)  # Same seed for fair comparison
    
    for _ in range(200):
        action = policy(obs)
        obs, reward, done, truncated, info = env.step(action)
        frame = env.render()
        frames.append(frame)
        if done or truncated:
            break
    
    all_frames.append(frames)

env.close()

# Now create side-by-side video using moviepy or opencv
```

### Example 3: Collecting Training Videos

```python
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecVideoRecorder, DummyVecEnv
import gym_ocean

def make_env():
    return gym.make('gym_ocean/OceanNavigation-v0', render_mode='rgb_array')

# Create vectorized environment
env = DummyVecEnv([make_env])

# Wrap with video recorder
env = VecVideoRecorder(
    env,
    video_folder='./videos',
    record_video_trigger=lambda x: x % 1000 == 0,  # Every 1000 steps
    video_length=200
)

# Train (videos are recorded automatically)
model = PPO('MlpPolicy', env, verbose=1)
model.learn(total_timesteps=10000)
```

## Video Recording

### Method 1: RecordVideo Wrapper (Recommended)

Gymnasium's built-in wrapper handles everything automatically:

```python
import gymnasium as gym
from gymnasium.wrappers import RecordVideo
import gym_ocean

env = gym.make('gym_ocean/OceanNavigation-v0', render_mode='rgb_array')

# Wrap environment
env = RecordVideo(
    env,
    video_folder='./videos',
    episode_trigger=lambda x: True,  # Record all episodes
    name_prefix='auv_navigation'
)

# Use normally - videos are saved automatically
obs, info = env.reset()
for _ in range(500):
    obs, reward, done, truncated, info = env.step(action)
    if done or truncated:
        break

env.close()  # Triggers video save
```

**Output:** `./videos/auv_navigation-episode-0.mp4`

### Method 2: Manual Frame Collection

For more control, collect frames manually:

```python
import gymnasium as gym
import gym_ocean
import numpy as np

env = gym.make('gym_ocean/OceanNavigation-v0', render_mode='rgb_array')

frames = []
obs, info = env.reset()

for _ in range(200):
    obs, reward, done, truncated, info = env.step(action)
    frame = env.render()  # Returns (H, W, 3) numpy array
    frames.append(frame)
    if done or truncated:
        break

env.close()

# Save using moviepy
from moviepy.editor import ImageSequenceClip
clip = ImageSequenceClip(frames, fps=10)
clip.write_videofile('output.mp4')

# OR save using opencv
import cv2
height, width = frames[0].shape[:2]
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter('output.mp4', fourcc, 10.0, (width, height))
for frame in frames:
    out.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
out.release()
```

### Method 3: GIF Animation

Create lightweight GIFs for documentation:

```python
from PIL import Image
import gymnasium as gym
import gym_ocean

env = gym.make('gym_ocean/OceanNavigation-v0', render_mode='rgb_array')

frames = []
obs, info = env.reset()

for _ in range(100):
    obs, reward, done, truncated, info = env.step(action)
    frame = env.render()
    frames.append(Image.fromarray(frame))
    if done or truncated:
        break

env.close()

# Save as GIF
frames[0].save(
    'auv_navigation.gif',
    save_all=True,
    append_images=frames[1:],
    duration=100,  # ms per frame
    loop=0
)
```

## Performance Considerations

### Frame Rate Control

Control rendering frequency to balance visualization quality and performance:

```python
# In environment creation
env = gym.make(
    'gym_ocean/OceanNavigation-v0',
    render_mode='human'
)

# The renderer uses render_fps from metadata (default: 10 FPS)
# You can modify it by subclassing or configuration
```

### Memory Management

RGB array mode can consume significant memory:

```python
# Calculate memory usage
frame_size = 1920 * 1080 * 3  # pixels * RGB
num_frames = 1000
total_mb = (frame_size * num_frames) / (1024 * 1024)
print(f"Estimated memory: {total_mb:.2f} MB")

# For long episodes, save frames incrementally
import gymnasium as gym
import gym_ocean
import imageio

env = gym.make('gym_ocean/OceanNavigation-v0', render_mode='rgb_array')
writer = imageio.get_writer('video.mp4', fps=10)

obs, info = env.reset()
for _ in range(10000):
    obs, reward, done, truncated, info = env.step(action)
    frame = env.render()
    writer.append_data(frame)  # Write immediately, don't accumulate
    if done or truncated:
        break

writer.close()
env.close()
```

### Headless Servers

On headless servers (no display), use virtual display:

```bash
# Install virtual display
sudo apt-get install xvfb

# Run with virtual display
xvfb-run -a python train.py

# Or in Python
from pyvirtualdisplay import Display
display = Display(visible=0, size=(1400, 900))
display.start()

# Your code here
env = gym.make('gym_ocean/OceanNavigation-v0', render_mode='rgb_array')
# ...

display.stop()
```

### Benchmarks

Typical performance on modern hardware:

| Mode | Steps/sec | Use Case |
|------|-----------|----------|
| None | 1000-5000 | Training |
| human (10 FPS) | 10-30 | Debugging |
| rgb_array (10 FPS) | 10-30 | Recording |

## Troubleshooting

### Issue: "No display found"

**Symptom:** `RuntimeError: Cannot connect to X server`

**Solutions:**
1. Use `render_mode='rgb_array'` instead of `'human'`
2. Set up virtual display (see Headless Servers above)
3. Use SSH with X11 forwarding: `ssh -X user@server`

### Issue: Slow rendering

**Symptom:** FPS < 5

**Solutions:**
1. Reduce `render_fps` in environment metadata
2. Use smaller figure size
3. Enable caching (already implemented)
4. Close other applications

### Issue: Memory leak

**Symptom:** Memory usage grows over time

**Solutions:**
1. Call `env.close()` after each episode
2. Don't accumulate all frames in memory
3. Write frames to disk incrementally
4. Use video writers instead of lists

### Issue: Blank or frozen window

**Symptom:** Window opens but shows nothing

**Solutions:**
1. Ensure `env.render()` is called in the loop
2. Check if step() is being called
3. Try adding `plt.pause(0.001)` manually
4. Update matplotlib: `pip install -U matplotlib`

### Issue: RecordVideo not saving

**Symptom:** No video files created

**Solutions:**
1. Ensure `render_mode='rgb_array'`
2. Call `env.close()` (triggers save)
3. Check `video_folder` exists and is writable
4. Install video codec: `pip install moviepy`
5. Check episode_trigger condition

## API Reference

### Environment Creation

```python
gymnasium.make(
    'gym_ocean/OceanNavigation-v0',
    render_mode: Optional[str] = None,  # 'human', 'rgb_array', or None
    **kwargs
)
```

### render() Method

```python
env.render() -> Optional[np.ndarray]
```

**Returns:**
- `None` if `render_mode` is `None` or `'human'`
- `np.ndarray` of shape `(height, width, 3)` if `render_mode` is `'rgb_array'`

**Frame format (rgb_array):**
- dtype: `uint8`
- shape: `(height, width, 3)`
- channels: RGB (not BGR)
- range: 0-255

### close() Method

```python
env.close() -> None
```

Closes the rendering window and releases resources. Always call this when done!

### Metadata

```python
env.metadata = {
    'render_modes': ['human', 'rgb_array'],
    'render_fps': 10
}
```

## Integration with RL Libraries

### Stable-Baselines3

```python
from stable_baselines3 import PPO
import gymnasium as gym
import gym_ocean

# Training (no rendering)
env = gym.make('gym_ocean/OceanNavigation-v0')
model = PPO('MlpPolicy', env, verbose=1)
model.learn(total_timesteps=100000)

# Evaluation (with rendering)
eval_env = gym.make('gym_ocean/OceanNavigation-v0', render_mode='human')
obs, info = eval_env.reset()
for _ in range(500):
    action, _states = model.predict(obs, deterministic=True)
    obs, reward, done, truncated, info = eval_env.step(action)
    eval_env.render()
    if done or truncated:
        break
eval_env.close()
```

### Ray RLlib

```python
from ray.rllib.algorithms.ppo import PPO
import gymnasium as gym
import gym_ocean

# Training
config = {
    "env": "gym_ocean/OceanNavigation-v0",
    "env_config": {},  # No render_mode for training
    "num_workers": 4,
}
algo = PPO(config=config)
algo.train()

# Evaluation with rendering
eval_env = gym.make('gym_ocean/OceanNavigation-v0', render_mode='human')
# ... evaluation code ...
```

### CleanRL

```python
import gymnasium as gym
import gym_ocean

# CleanRL typically handles rendering via command-line args
if args.capture_video:
    env = gym.make(args.env_id, render_mode='rgb_array')
    env = RecordVideo(env, f"videos/{run_name}")
else:
    env = gym.make(args.env_id)
```

## Best Practices

1. **Development:** Use `render_mode='human'` for debugging
2. **Training:** Use no render_mode (None) for maximum speed
3. **Evaluation:** Use `render_mode='rgb_array'` with RecordVideo
4. **Always close:** Call `env.close()` to prevent memory leaks
5. **Separate environments:** Don't switch render_mode on the fly; create new env
6. **Batch videos:** Record every N episodes, not every episode
7. **Frame rate:** Use 10 FPS for development, 30 FPS for publication videos

## Examples

See `examples/render_demo.py` for complete runnable examples of all rendering modes.

## Future Enhancements

Planned improvements:
- [ ] Configurable layout (1x2, 3x2, etc.)
- [ ] Plotly-based interactive rendering
- [ ] WebGL 3D rendering for web browsers
- [ ] Customizable color schemes
- [ ] Additional metrics panels
- [ ] Replay buffer visualization

## References

- [Gymnasium Rendering Documentation](https://gymnasium.farama.org/api/env/#gymnasium.Env.render)
- [RecordVideo Wrapper](https://gymnasium.farama.org/api/wrappers/misc_wrappers/#gymnasium.wrappers.RecordVideo)
- [Matplotlib Animation](https://matplotlib.org/stable/api/animation_api.html)

