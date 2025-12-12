# Gym-Ocean Subagent Usage Guide

**Date**: 2025-12-11
**Version**: 1.0

## Overview

Gym-ocean now includes 8 specialized AI subagents to accelerate your research workflow. Each agent is an expert in a specific domain and can be invoked on-demand to handle complex tasks.

## Available Subagents

| ID | Name | Primary Use Cases |
|----|------|-------------------|
| `arxiv-researcher` | ArXiv Research Assistant | Find papers, summarize research, suggest citations |
| `training-optimizer` | RL Training Optimizer | Design training pipelines, tune hyperparameters, manage curriculum |
| `config-manager` | Environment Configuration Manager | Create YAML configs, design benchmarks, compose rewards |
| `visualization-expert` | Visualization & Analysis Expert | Generate plots, visualize trajectories, analyze experiments |
| `navigation-specialist` | Navigation & Control Specialist | Implement guidance laws, optimize controllers, design paths |
| `vehicle-dynamics-expert` | Vehicle Dynamics Expert | Create vehicle models, tune parameters, validate physics |
| `ocean-environment-designer` | Ocean Environment Designer | Configure waves/currents, load terrain, create obstacles |
| `paper-writer` | Scientific Paper Writer | Write paper sections, format LaTeX, manage citations |

## How to Invoke Subagents

### Method 1: Using the Task Tool (Recommended)

In your conversation with Claude Code, use the Task tool with the appropriate subagent:

```
Can you use the training-optimizer agent to help me design a PPO training pipeline for path following with curriculum learning?
```

Claude will automatically invoke the subagent with your request.

### Method 2: Direct Request

Simply mention the agent by name in your message:

```
@training-optimizer: Design a curriculum for path following, starting with calm waters and progressing to rough seas with obstacles.
```

### Method 3: Context-Aware Invocation

Claude Code will automatically suggest relevant agents based on your task:

```
User: "I need to find recent papers on deep RL for AUV control"
Claude: I'll use the arxiv-researcher agent to search for relevant papers...
```

## Detailed Usage Examples

### 1. ArXiv Research Assistant

**Use When**:
- Starting a literature review
- Looking for specific algorithms or methods
- Seeking citations for your paper
- Tracking recent advances in a field

**Example Requests**:
```
@arxiv-researcher: Find recent papers (2023-2025) on Safe RL for autonomous underwater vehicles

@arxiv-researcher: What are the state-of-the-art methods for AUV path following under ocean currents?

@arxiv-researcher: Summarize the paper arXiv:2304.12345 and extract the algorithm details

@arxiv-researcher: Suggest 5 foundational papers I should cite in my AUV control introduction
```

**What It Provides**:
- Curated paper lists with relevance rankings
- Paper summaries with key contributions
- Algorithm extraction and implementation suggestions
- BibTeX entries for citations

---

### 2. RL Training Optimizer

**Use When**:
- Starting a new RL training run
- Training is unstable or diverging
- Need to optimize hyperparameters
- Implementing curriculum learning
- Scaling to multi-GPU training

**Example Requests**:
```
@training-optimizer: Design a PPO training pipeline for path following on a single 3090 GPU, with tensorboard logging

@training-optimizer: My SAC training is diverging after 200K steps. The reward was increasing but suddenly collapsed. Help me debug.

@training-optimizer: Create a curriculum learning schedule for hover task, progressing from no disturbance to 3m waves

@training-optimizer: Optimize PPO hyperparameters for the trajectory tracking task using Optuna

@training-optimizer: Configure multi-GPU training for 4 GPUs with appropriate batch size scaling
```

**What It Provides**:
- Complete training configurations
- Training scripts and commands
- Hyperparameter recommendations
- Curriculum stage definitions
- Debugging guidance for training issues
- Multi-GPU setup instructions

---

### 3. Environment Configuration Manager

**Use When**:
- Creating custom environment configs
- Designing new benchmarks
- Adjusting reward functions
- Setting up Safe RL constraints
- Modifying task parameters

**Example Requests**:
```
@config-manager: Create a medium difficulty config with 1.5m waves from north and 0.8 m/s crosscurrent

@config-manager: Design a benchmark for testing energy efficiency in path following

@config-manager: Adjust the hover task config to prioritize energy efficiency over position accuracy

@config-manager: Create a Safe RL config with collision and velocity constraints for obstacle avoidance

@config-manager: Generate a curriculum progression from beginner to expert for the docking task
```

**What It Provides**:
- Complete YAML configuration files
- Reward weight recommendations
- Curriculum stage definitions
- Validation of config correctness
- Documentation of config choices

---

### 4. Visualization & Analysis Expert

**Use When**:
- Analyzing training results
- Creating figures for papers
- Comparing algorithm performance
- Debugging policy behavior
- Generating experiment reports

**Example Requests**:
```
@visualization-expert: Plot the reward curves from my PPO training run in logs/ppo_run1/

@visualization-expert: Create a 2D trajectory visualization comparing PPO, SAC, and TD3 on the advanced curriculum stage

@visualization-expert: Generate a comprehensive experiment report for my path following benchmark

@visualization-expert: Analyze the control inputs from my trained policy and check for smoothness

@visualization-expert: Create a statistical comparison of 5 training runs with error bars and significance tests
```

**What It Provides**:
- Publication-quality plots (PNG, PDF)
- Trajectory visualizations (2D, 3D)
- Statistical analysis (t-tests, confidence intervals)
- Comprehensive reports (Markdown, LaTeX)
- Data analysis and insights

---

### 5. Navigation & Control Specialist

**Use When**:
- Implementing new guidance algorithms
- Optimizing controller parameters
- Designing complex trajectories
- Debugging navigation logic
- Testing control stability

**Example Requests**:
```
@navigation-specialist: Implement an ILOS guidance law with integral action for current compensation

@navigation-specialist: My PID heading controller is oscillating. Current gains are Kp=2.0, Ki=0.1, Kd=0.5. Help me tune it.

@navigation-specialist: Design a figure-8 trajectory for testing trajectory tracking

@navigation-specialist: Implement an MPC controller for path following with 10-step horizon

@navigation-specialist: Optimize the lookahead distance for LOS guidance on curved paths
```

**What It Provides**:
- Implementation of guidance algorithms
- Controller code (PID, MPC, etc.)
- Tuning recommendations
- Trajectory generation functions
- Stability analysis and testing code

---

### 6. Vehicle Dynamics Expert

**Use When**:
- Adding new vehicle models
- Tuning hydrodynamic parameters
- Validating physics accuracy
- Creating vehicle variants
- Implementing new integrators

**Example Requests**:
```
@vehicle-dynamics-expert: Add a BlueROV2 vehicle model based on NTNU, with 8 thrusters in vectored configuration

@vehicle-dynamics-expert: My NTNU vehicle is too sluggish. Increase agility by adjusting mass and damping parameters.

@vehicle-dynamics-expert: Validate the Remus100 dynamics against the sea trial data in data/remus_trials.csv

@vehicle-dynamics-expert: Create a damaged vehicle variant with 50% thrust capacity and 2× drag

@vehicle-dynamics-expert: Implement a 1st-order lag model for thruster dynamics with 0.2s time constant
```

**What It Provides**:
- Complete vehicle implementations
- Parameter tuning guidance
- Validation test code
- Actuator dynamics models
- Physics verification scripts

---

### 7. Ocean Environment Designer

**Use When**:
- Configuring wave spectra
- Designing current fields
- Loading bathymetry data
- Creating obstacle scenarios
- Setting up environmental disturbances

**Example Requests**:
```
@ocean-environment-designer: Configure a JONSWAP wave spectrum with Hs=3m and Tp=9s from the northwest

@ocean-environment-designer: Create a vortex current field centered at (200, 100) with 0.8 m/s strength

@ocean-environment-designer: Design an obstacle avoidance scenario with 20 random obstacles in a corridor

@ocean-environment-designer: Load GEBCO bathymetry for Monterey Bay and enable collision detection

@ocean-environment-designer: Create a realistic ocean environment for expert-level training with waves, shear current, and dynamic obstacles
```

**What It Provides**:
- Ocean configuration YAML
- Current field implementations
- Obstacle generation code
- Terrain integration
- Environmental disturbance models

---

### 8. Scientific Paper Writer

**Use When**:
- Writing paper sections
- Formatting LaTeX documents
- Creating figures and tables
- Managing bibliography
- Responding to reviews

**Example Requests**:
```
@paper-writer: Write an abstract for my PPO path following paper highlighting 92% success rate on advanced scenarios

@paper-writer: Create a LaTeX table comparing PPO, SAC, TD3 performance across curriculum stages

@paper-writer: Write the Method section describing gym-ocean's 6-DOF dynamics and JONSWAP wave model

@paper-writer: Format my benchmark results as an IEEE-style table with booktabs

@paper-writer: Help me respond to reviewer comments about missing MPC baseline comparison
```

**What It Provides**:
- Paper section drafts
- LaTeX formatted content
- Figure and table code
- BibTeX bibliography
- Review response letters

## Multi-Agent Collaboration Patterns

### Pattern 1: Research → Implementation → Training → Paper

```
1. @arxiv-researcher: Find papers on LOS guidance for AUVs
2. @navigation-specialist: Implement ILOS guidance based on findings
3. @training-optimizer: Train PPO with ILOS vs. baseline
4. @visualization-expert: Compare performance with plots
5. @paper-writer: Write results section
```

### Pattern 2: Environment Design → Training → Analysis

```
1. @ocean-environment-designer: Create challenging wave scenario
2. @config-manager: Set up training configuration
3. @training-optimizer: Run training with curriculum
4. @visualization-expert: Analyze results and failure modes
```

### Pattern 3: Vehicle Development → Validation → Documentation

```
1. @vehicle-dynamics-expert: Create new vehicle model
2. @training-optimizer: Test in simulation
3. @visualization-expert: Validate trajectory tracking
4. @paper-writer: Document vehicle parameters
```

### Pattern 4: Complete Research Workflow

```
1. @arxiv-researcher: Literature review
2. @config-manager: Design experimental scenarios
3. @training-optimizer: Run experiments (PPO, SAC, TD3)
4. @visualization-expert: Generate all figures
5. @paper-writer: Write complete paper draft
```

## Best Practices

### 1. Be Specific

❌ Bad: "Help me with training"
✅ Good: "@training-optimizer: Design a PPO curriculum for path following, starting at 100m straight path with no current, progressing to 500m complex path with 1.5m waves"

### 2. Provide Context

When continuing from previous work, remind the agent:
```
@visualization-expert: Using the training logs from my PPO run in logs/ppo_20251211/, create reward and success rate curves
```

### 3. Chain Agents for Complex Tasks

Don't ask one agent to do everything:
```
# Instead of asking training-optimizer to also visualize
@training-optimizer: Run PPO training on path following
[wait for completion]
@visualization-expert: Plot the results from the training run
```

### 4. Use Agents for Their Expertise

Each agent has deep domain knowledge:
- **ArXiv agent** knows about recent research and can suggest cutting-edge methods
- **Training agent** knows RL best practices and debugging strategies
- **Config agent** understands reward shaping and environment design
- **Navigation agent** knows control theory and can implement complex algorithms

### 5. Iterate with Feedback

Agents can refine their outputs:
```
@paper-writer: Write the introduction
[review output]
"Can you make it more concise and add a stronger motivation about ocean exploration?"
```

## Troubleshooting

### Issue: Agent doesn't have access to file

**Solution**: Check the agent's `config.json` permissions. For example, if visualization-expert can't read your log files:
```json
{
  "permissions": {
    "allow": [
      "Read:logs/*"  # Make sure this is included
    ]
  }
}
```

### Issue: Agent gives generic advice instead of specific code

**Solution**: Be more explicit about wanting implementation:
```
# Instead of
@navigation-specialist: How do I implement MPC?

# Use
@navigation-specialist: Write the complete Python implementation of MPC controller for trajectory tracking, including the optimization loop
```

### Issue: Agents conflict or duplicate work

**Solution**: Invoke agents sequentially, not simultaneously. Let one agent finish before calling another.

### Issue: Agent doesn't understand gym-ocean specifics

**Solution**: All agents have access to CLAUDE.md which documents gym-ocean architecture. If an agent seems confused, remind it:
```
@config-manager: Check CLAUDE.md for the config system structure, then create a benchmark config
```

## Cheat Sheet

Quick reference for common tasks:

| Task | Agent | Example Command |
|------|-------|-----------------|
| Find papers | arxiv-researcher | `Find papers on Safe RL for robots` |
| Start training | training-optimizer | `Design PPO training for path following` |
| Create config | config-manager | `Create medium difficulty config` |
| Plot results | visualization-expert | `Plot reward curve from logs/` |
| Implement controller | navigation-specialist | `Implement ILOS guidance` |
| Add vehicle | vehicle-dynamics-expert | `Add BlueROV2 vehicle model` |
| Configure ocean | ocean-environment-designer | `Set up 3m waves from north` |
| Write paper | paper-writer | `Write abstract for my experiment` |

## Advanced Usage

### Custom Agent Configurations

You can modify agent configs in `.claude/subagents/{agent-id}/config.json` to:
- Change permissions
- Adjust context limits
- Modify temperature (creativity level)
- Enable/disable specific tools

### Adding New Agents

To create a new specialized agent:

1. Create directory: `.claude/subagents/{new-agent-id}/`
2. Add `prompt.md` with agent instructions
3. Add `config.json` with permissions
4. Register in `.claude/subagents/config.json`

### Agent Context Inheritance

All agents inherit your project context (CLAUDE.md), so they understand:
- Gym-ocean architecture
- Available tasks and vehicles
- Configuration system
- Testing practices

## Getting Help

- **Agent not working?** Check `.claude/subagents/config.json` to verify it's enabled
- **Permission errors?** Review the agent's `config.json` permissions
- **Unexpected behavior?** Read the agent's `prompt.md` to understand its expertise
- **Feature request?** Modify the agent's prompt or create a new agent

## Summary

The subagent system provides 8 specialized experts to handle different aspects of gym-ocean research:

1. **ArXiv Researcher**: Find and summarize papers
2. **Training Optimizer**: Design and run RL experiments
3. **Config Manager**: Create environment configurations
4. **Visualization Expert**: Analyze and visualize results
5. **Navigation Specialist**: Implement control algorithms
6. **Vehicle Dynamics Expert**: Model vehicle physics
7. **Ocean Environment Designer**: Configure ocean scenarios
8. **Paper Writer**: Write and format papers

Use them individually or in combination to accelerate your research workflow. Each agent has deep expertise in its domain and can provide detailed, actionable guidance.

Happy researching! 🌊🤖
