# 渲染功能修复

日期：2025-12-02

## 问题

用户使用 `python baselines/quick_test.py --config path_following/tests/reward_test --render` 时没有渲染窗口。

## 原因分析

1. `create_env_from_config()` 函数没有支持 `render_mode` 参数
2. 环境在创建时需要指定 `render_mode='human'` 才能启用可视化
3. 需要安装 `plotly` 库才能使用交互式可视化

## 修复内容

### 1. 更新 `gym_ocean/config/__init__.py`

在 `create_env_from_config()` 函数中添加 `render_mode` 参数支持：

```python
def create_env_from_config(
    name: str, 
    task: Optional[str] = None, 
    render_mode: Optional[str] = None,  # 新增
    **overrides
):
    # ...
    env_kwargs = {'config': composed}
    
    # 添加 render_mode 支持
    if render_mode is not None:
        env_kwargs['render_mode'] = render_mode
    
    # ...
    return AUVEnv(**env_kwargs)
```

### 2. 更新 `baselines/quick_test.py`

简化环境创建逻辑，直接使用 `render_mode` 参数：

```python
# 之前：复杂的条件创建
if render:
    # 手动构建所有参数...
else:
    env = create_env_from_config(config_name)

# 之后：简洁的统一创建
render_mode = 'human' if render else None
env = create_env_from_config(config_name, render_mode=render_mode)
```

添加渲染控制和延迟：

```python
if render:
    env.render()
    time.sleep(0.05)  # 控制帧率为20 FPS
```

### 3. 创建文档

**新文件**: `baselines/RENDERING_SETUP.md`
- 安装说明
- 使用方法
- 渲染模式说明
- 常见问题解答

## 使用方法

### 安装依赖

```bash
pip install plotly
```

### 使用渲染

```bash
# 快速测试（带渲染）
python baselines/quick_test.py --config path_following/tests/reward_test --render --episodes 3

# 不带渲染（更快）
python baselines/quick_test.py --config path_following/tests/reward_test --episodes 5
```

### 在代码中使用

```python
from gym_ocean.config import create_env_from_config

# 带渲染
env = create_env_from_config('path_following/tests/reward_test', render_mode='human')

# 不带渲染
env = create_env_from_config('path_following/tests/reward_test')
```

## 渲染模式

| 模式 | 说明 | 用途 |
|-----|------|-----|
| `None` | 不渲染 | 训练（最快） |
| `'human'` | 交互式可视化 | 测试、调试 |
| `'rgb_array'` | 返回RGB数组 | 录制视频 |

## 验证

测试命令：

```bash
python3 -c "
from gym_ocean.config import create_env_from_config

# 测试无渲染
env = create_env_from_config('path_following/tests/reward_test')
print(f'Without render: render_mode = {env.render_mode}')
env.close()

# 测试有渲染
env = create_env_from_config('path_following/tests/reward_test', render_mode='human')
print(f'With render: render_mode = {env.render_mode}')
env.close()

print('✓ Render mode parameter is working!')
"
```

输出：
```
Without render: render_mode = None
With render: render_mode = human
✓ Render mode parameter is working!
```

## 性能建议

1. **训练时不使用渲染** - 渲染会显著降低训练速度
   ```bash
   python baselines/train.py --config path_following/tests/reward_test --algo ppo
   ```

2. **测试时使用渲染** - 验证agent行为
   ```bash
   python baselines/quick_test.py --config path_following/tests/reward_test --render
   ```

3. **评估时选择性渲染** - 只渲染部分episode
   ```bash
   python baselines/evaluate.py --model best_model.zip --render --n_episodes 3
   ```

## 更新的文件

1. `gym_ocean/config/__init__.py` - 添加 render_mode 参数
2. `baselines/quick_test.py` - 简化渲染逻辑，添加帧率控制
3. `baselines/RENDERING_SETUP.md` - 新建渲染设置文档
4. `gym_ocean/config/path_following/tests/README.md` - 更新使用说明
5. `QUICK_START_REWARD_TEST.md` - 添加依赖安装说明

## 注意事项

1. **plotly 依赖**: 交互式可视化需要安装 plotly
2. **macOS 兼容性**: 某些旧版本 macOS 可能有渲染库兼容问题
3. **性能影响**: 渲染会降低仿真速度，训练时应禁用

## 下一步改进

1. 考虑添加 matplotlib 作为备选渲染后端
2. 添加录制视频的便捷工具
3. 优化渲染性能，支持批量渲染

