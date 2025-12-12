# Gym-Ocean Subagents

This directory contains 8 specialized AI agents for gym-ocean research.

## Quick Start

Invoke agents in your conversation with Claude Code:

```
@arxiv-researcher: Find recent papers on deep RL for AUV control

@training-optimizer: Design a PPO training pipeline for path following

@config-manager: Create a medium difficulty config with waves and current

@visualization-expert: Plot my training results from logs/ppo_run1/

@navigation-specialist: Implement ILOS guidance law

@vehicle-dynamics-expert: Add a BlueROV2 vehicle model

@ocean-environment-designer: Configure 3m JONSWAP waves from northwest

@paper-writer: Write an abstract for my path following paper
```

## Available Agents

| Agent | Expertise |
|-------|-----------|
| **arxiv-researcher** | Paper search, literature review, citations |
| **training-optimizer** | RL training, hyperparameters, curriculum learning |
| **config-manager** | YAML configs, benchmarks, reward shaping |
| **visualization-expert** | Plots, trajectory visualization, analysis |
| **navigation-specialist** | Guidance laws, controllers, path planning |
| **vehicle-dynamics-expert** | Vehicle models, hydrodynamics, physics |
| **ocean-environment-designer** | Waves, currents, terrain, obstacles |
| **paper-writer** | Paper writing, LaTeX, figures, citations |

## Documentation

Full usage guide: `documents/guides/2025-12-11_subagent_usage_guide.md`

Architecture design: `documents/architecture/2025-12-11_subagent_architecture.md`

## Agent Structure

Each agent has:
- `prompt.md`: Agent instructions and expertise
- `config.json`: Permissions and tool access

Main registry: `config.json`

## Customization

To modify an agent:
1. Edit its `prompt.md` for behavior changes
2. Edit its `config.json` for permission changes
3. Restart Claude Code to reload

To disable an agent:
```json
{
  "id": "agent-name",
  "enabled": false
}
```

## Support

- Check agent prompts to understand their capabilities
- Read the usage guide for detailed examples
- Agents inherit project context from CLAUDE.md
