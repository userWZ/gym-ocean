# Gym-Ocean Subagent Architecture Design

**Date**: 2025-12-11
**Purpose**: Design document for specialized AI agents to enhance gym-ocean development workflow

## Overview

This document defines 8 specialized subagents for the gym-ocean project, each with specific responsibilities, tools, and interfaces. These agents work collaboratively to support research, development, training, and documentation tasks.

---

## Agent Architecture

### 1. Training Agent

**Role**: RL training orchestration and hyperparameter optimization

**Responsibilities**:
- Configure and launch PPO/SAC/TD3/DDPG training jobs
- Manage hyperparameter tuning (Optuna/Ray Tune integration)
- Handle multi-GPU distributed training
- Monitor training metrics (TensorBoard, WandB)
- Implement curriculum learning progressions
- Auto-restart failed training runs

**Core Capabilities**:
- Parse training configs (YAML)
- Generate training scripts from templates
- Launch background training jobs
- Query training status and logs
- Analyze convergence and suggest adjustments

**Tools Required**:
- `Bash` - Execute training scripts
- `Read` - Load config files
- `Edit` - Modify hyperparameters
- `Write` - Generate training scripts
- `Glob/Grep` - Find training logs

**API Interface**:
```python
class TrainingAgent:
    def start_training(
        self,
        task: str,              # 'path_following', 'hover', etc.
        algorithm: str,         # 'ppo', 'sac', 'td3'
        config: str,            # Config preset or path
        num_gpus: int = 1,
        wandb_project: str = None
    ) -> str:                   # Returns job_id
        """Launch training job"""

    def monitor_training(self, job_id: str) -> Dict:
        """Get training metrics"""

    def tune_hyperparameters(
        self,
        task: str,
        algorithm: str,
        search_space: Dict,
        num_trials: int = 50
    ) -> Dict:
        """Run hyperparameter optimization"""

    def implement_curriculum(
        self,
        stages: List[str],      # ['beginner', 'intermediate', 'advanced']
        success_threshold: float = 0.8
    ) -> None:
        """Auto-progress through curriculum"""
```

**Example Usage**:
```python
# User: "Train PPO on path following with auto thrust, use 4 GPUs"
agent.start_training(
    task='path_following',
    algorithm='ppo',
    config='path_following/curriculum/beginner',
    num_gpus=4
)
```

---

### 2. Environment Configuration Agent

**Role**: YAML configuration management and environment setup

**Responsibilities**:
- Create/modify task configs
- Design benchmark scenarios
- Compose reward/cost components
- Validate config schemas
- Generate config variants for ablation studies

**Core Capabilities**:
- Parse and compose YAML configs
- Understand config inheritance (defaults → task → preset)
- Validate against schemas
- Generate config documentation
- Create config presets from natural language

**Tools Required**:
- `Read/Write/Edit` - Manage YAML files
- `Glob` - Find config files
- `Bash` - Validate configs with Python

**API Interface**:
```python
class ConfigAgent:
    def create_config(
        self,
        base_config: str,
        modifications: Dict,
        output_path: str
    ) -> str:
        """Create new config from base + mods"""

    def design_benchmark(
        self,
        name: str,
        difficulty: str,        # 'easy', 'medium', 'hard'
        features: List[str],    # ['waves', 'currents', 'obstacles']
        constraints: Dict = None
    ) -> str:
        """Design benchmark scenario"""

    def compose_rewards(
        self,
        components: List[str],  # ['tracking', 'energy', 'collision']
        weights: Dict[str, float] = None
    ) -> Dict:
        """Compose reward function"""

    def validate_config(self, config_path: str) -> Dict:
        """Validate config and return errors"""
```

**Example Usage**:
```python
# User: "Create a medium difficulty config with JONSWAP waves and 5 obstacles"
agent.design_benchmark(
    name='medium_waves_obstacles',
    difficulty='medium',
    features=['jonswap_waves', 'obstacles'],
    constraints={'num_obstacles': 5, 'significant_wave_height': 2.0}
)
```

---

### 3. Visualization & Analysis Agent

**Role**: Data visualization, trajectory analysis, and report generation

**Responsibilities**:
- Plot training curves (reward, loss, success rate)
- Visualize AUV trajectories (2D/3D)
- Analyze episode data (path deviation, energy consumption)
- Generate comparative plots (algorithm benchmarks)
- Create experiment reports (Markdown/LaTeX)
- Render videos of policy execution

**Core Capabilities**:
- Parse training logs and tensorboard data
- Generate matplotlib/plotly visualizations
- Create animations with gym rendering
- Statistical analysis (t-tests, confidence intervals)
- Report generation with embedded plots

**Tools Required**:
- `Bash` - Run plotting scripts
- `Read` - Load log files
- `Write` - Generate reports
- `Glob` - Find relevant data files

**API Interface**:
```python
class VisualizationAgent:
    def plot_training_curves(
        self,
        log_paths: List[str],
        metrics: List[str] = ['reward', 'success_rate'],
        output_path: str = None
    ) -> str:
        """Generate training curve plots"""

    def visualize_trajectory(
        self,
        episode_data: str,      # Path to episode npz/csv
        show_path: bool = True,
        show_ocean: bool = True,
        output_video: str = None
    ) -> str:
        """Create trajectory visualization"""

    def compare_algorithms(
        self,
        results: Dict[str, str],  # {algo_name: log_path}
        benchmark: str,
        metrics: List[str]
    ) -> str:
        """Generate comparison report"""

    def analyze_failures(
        self,
        failed_episodes: List[str]
    ) -> Dict:
        """Analyze failure modes"""
```

**Example Usage**:
```python
# User: "Visualize the last 10 episodes and create a comparison report"
agent.plot_training_curves(
    log_paths=['logs/ppo_run1/', 'logs/sac_run1/'],
    metrics=['reward', 'path_error', 'energy']
)
```

---

### 4. Navigation & Control Agent

**Role**: Navigation algorithm development and control system design

**Responsibilities**:
- Implement guidance laws (LOS, ALOS, ILOS, PID, MPC)
- Optimize PathFollower/TrajectoryTracker parameters
- Design complex trajectories (Lissajous, Dubins, B-splines)
- Debug navigation logic
- Implement Safe RL constraints
- Test control stability

**Core Capabilities**:
- Understand control theory (PID, MPC, LQR)
- Implement guidance algorithms
- Tune control parameters
- Analyze control performance
- Design trajectory generators

**Tools Required**:
- `Read/Write/Edit` - Modify navigation code
- `Bash` - Run tests
- `Glob/Grep` - Find navigation modules

**API Interface**:
```python
class NavigationAgent:
    def implement_guidance_law(
        self,
        method: str,            # 'los', 'mpc', 'pid'
        parameters: Dict,
        test_scenario: str
    ) -> str:
        """Implement guidance algorithm"""

    def optimize_controller(
        self,
        controller_type: str,   # 'path_follower', 'trajectory_tracker'
        objective: str,         # 'path_error', 'energy', 'stability'
        config: str
    ) -> Dict:
        """Optimize controller parameters"""

    def design_trajectory(
        self,
        shape: str,             # 'circle', 'lissajous', 'dubins'
        parameters: Dict,
        duration: float
    ) -> str:
        """Generate trajectory definition"""

    def test_stability(
        self,
        controller_path: str,
        disturbances: List[str]  # ['waves', 'current', 'noise']
    ) -> Dict:
        """Test control stability"""
```

**Example Usage**:
```python
# User: "Implement an MPC controller for trajectory tracking"
agent.implement_guidance_law(
    method='mpc',
    parameters={'horizon': 10, 'weights': {'tracking': 1.0, 'effort': 0.1}},
    test_scenario='trajectory_tracking/benchmarks/circle_tracking'
)
```

---

### 5. Vehicle Dynamics Agent

**Role**: AUV modeling and dynamics simulation

**Responsibilities**:
- Add new vehicle models (BlueROV2, LAUV, etc.)
- Tune hydrodynamic parameters (mass, damping, added mass)
- Implement different integrators (RK45, RK4, Euler)
- Model actuator dynamics (thrusters, control surfaces)
- Validate physics accuracy
- Create vehicle variants (damaged, degraded)

**Core Capabilities**:
- Understand 6-DOF marine vehicle dynamics
- Parse vehicle parameter files
- Implement numerical integrators
- Validate against real data
- Design actuator models

**Tools Required**:
- `Read/Write/Edit` - Modify vehicle code
- `Bash` - Run physics tests
- `Glob/Grep` - Find vehicle definitions

**API Interface**:
```python
class VehicleDynamicsAgent:
    def create_vehicle_model(
        self,
        name: str,
        base_vehicle: str = None,  # Clone from existing
        parameters: Dict = None
    ) -> str:
        """Create new vehicle model"""

    def tune_parameters(
        self,
        vehicle: str,
        target_behavior: Dict,  # {'max_speed': 2.0, 'turn_radius': 5.0}
        reference_data: str = None
    ) -> Dict:
        """Tune hydrodynamic parameters"""

    def implement_integrator(
        self,
        method: str,            # 'rk45', 'rk4', 'euler'
        adaptive: bool = False
    ) -> str:
        """Add integration scheme"""

    def validate_physics(
        self,
        vehicle: str,
        test_cases: List[str]   # ['surge', 'heave', 'yaw']
    ) -> Dict:
        """Validate dynamics accuracy"""
```

**Example Usage**:
```python
# User: "Add a BlueROV2 model based on NTNU, with heavier mass"
agent.create_vehicle_model(
    name='bluerov2',
    base_vehicle='ntnu',
    parameters={'mass': 11.5, 'length': 0.457}
)
```

---

### 6. Ocean Environment Agent

**Role**: Environmental modeling and disturbance generation

**Responsibilities**:
- Configure JONSWAP wave spectrum
- Design current fields (uniform, shear, vortex)
- Integrate GEBCO bathymetry data
- Create obstacle scenarios
- Model time-varying disturbances
- Generate realistic ocean conditions

**Core Capabilities**:
- Understand ocean dynamics (waves, currents, tides)
- Configure wave spectral models
- Design spatial current fields
- Load and process terrain data
- Create obstacle layouts

**Tools Required**:
- `Read/Write/Edit` - Modify ocean configs
- `Bash` - Run visualization scripts
- `Glob` - Find resource files

**API Interface**:
```python
class OceanEnvironmentAgent:
    def configure_waves(
        self,
        spectrum: str = 'jonswap',
        significant_height: float = 2.0,
        peak_period: float = 8.0,
        direction: float = 0.0
    ) -> Dict:
        """Configure wave model"""

    def design_current_field(
        self,
        pattern: str,           # 'uniform', 'shear', 'vortex', 'gulf_stream'
        magnitude: float,
        spatial_variation: bool = True
    ) -> str:
        """Create current field definition"""

    def load_terrain(
        self,
        gebco_file: str,
        region: Tuple[float, float, float, float],  # (lat_min, lat_max, lon_min, lon_max)
        resolution: float = 100.0  # meters
    ) -> str:
        """Load bathymetry data"""

    def create_obstacles(
        self,
        layout: str,            # 'random', 'corridor', 'maze'
        num_obstacles: int,
        size_range: Tuple[float, float]
    ) -> List[Dict]:
        """Generate obstacle field"""
```

**Example Usage**:
```python
# User: "Create strong current scenario with 3m waves from north"
agent.configure_waves(
    significant_height=3.0,
    peak_period=10.0,
    direction=0.0  # From north
)
agent.design_current_field(
    pattern='shear',
    magnitude=1.5,
    spatial_variation=True
)
```

---

### 7. ArXiv MCP Agent

**Role**: Literature search and research integration

**Responsibilities**:
- Query arXiv for relevant papers (AUV, RL, marine robotics)
- Summarize paper abstracts and key findings
- Track recent advances in related fields
- Suggest relevant papers for citation
- Extract algorithms/methods from papers
- Monitor new publications

**Core Capabilities**:
- Search arXiv API with complex queries
- Parse LaTeX papers
- Extract key information (algorithms, results)
- Summarize technical content
- Track citation networks

**Tools Required**:
- `WebFetch` - Query arXiv API
- `WebSearch` - Broader literature search
- `Read/Write` - Store paper summaries

**API Interface**:
```python
class ArXivMCPAgent:
    def search_papers(
        self,
        query: str,
        categories: List[str] = ['cs.RO', 'cs.LG', 'cs.SY'],
        max_results: int = 20,
        sort_by: str = 'relevance'  # 'relevance', 'lastUpdatedDate', 'submittedDate'
    ) -> List[Dict]:
        """Search arXiv papers"""

    def summarize_paper(
        self,
        arxiv_id: str,
        focus: str = 'method'   # 'method', 'results', 'full'
    ) -> str:
        """Generate paper summary"""

    def extract_algorithm(
        self,
        arxiv_id: str,
        algorithm_name: str = None
    ) -> Dict:
        """Extract algorithm details"""

    def suggest_citations(
        self,
        topic: str,
        context: str,           # Current paper section
        num_suggestions: int = 5
    ) -> List[Dict]:
        """Suggest relevant citations"""

    def track_recent(
        self,
        topics: List[str],
        since_date: str = None  # 'YYYY-MM-DD'
    ) -> List[Dict]:
        """Monitor recent publications"""
```

**Example Usage**:
```python
# User: "Find recent papers on deep RL for AUV path following"
papers = agent.search_papers(
    query='deep reinforcement learning autonomous underwater vehicle path following',
    categories=['cs.RO', 'cs.LG'],
    max_results=10,
    sort_by='lastUpdatedDate'
)

# User: "Summarize the method from paper arXiv:2304.12345"
summary = agent.summarize_paper(
    arxiv_id='2304.12345',
    focus='method'
)
```

---

### 8. Paper Writing Agent

**Role**: Scientific paper composition and formatting

**Responsibilities**:
- Write paper sections (Abstract, Method, Results, Conclusion)
- Format LaTeX documents (IEEE, Springer, arXiv templates)
- Generate figures and tables
- Format citations (BibTeX)
- Structure experimental results
- Proofread and improve clarity
- Generate response letters for reviews

**Core Capabilities**:
- Academic writing in technical domains
- LaTeX formatting and compilation
- Figure/table generation (matplotlib → pgfplots)
- BibTeX management
- Result presentation and analysis
- Respond to reviewer comments

**Tools Required**:
- `Read/Write/Edit` - Manage LaTeX files
- `Bash` - Compile LaTeX documents
- `Glob` - Find paper resources

**API Interface**:
```python
class PaperWritingAgent:
    def write_section(
        self,
        section: str,           # 'abstract', 'introduction', 'method', 'results', 'conclusion'
        context: Dict,          # Paper context and structure
        style: str = 'ieee',    # 'ieee', 'springer', 'arxiv'
        max_words: int = None
    ) -> str:
        """Generate paper section"""

    def format_results(
        self,
        experiment_data: Dict,
        presentation: str = 'table'  # 'table', 'figure', 'both'
    ) -> str:
        """Format experimental results"""

    def create_figure(
        self,
        data_path: str,
        caption: str,
        label: str,
        format: str = 'pgfplots'  # 'pgfplots', 'includegraphics'
    ) -> str:
        """Generate LaTeX figure code"""

    def manage_citations(
        self,
        papers: List[Dict],
        style: str = 'ieee'
    ) -> str:
        """Generate BibTeX entries"""

    def proofread(
        self,
        text: str,
        focus: str = 'clarity'  # 'clarity', 'grammar', 'technical'
    ) -> Dict:
        """Suggest improvements"""

    def respond_to_reviews(
        self,
        reviews: List[str],
        paper_path: str
    ) -> str:
        """Generate review response letter"""
```

**Example Usage**:
```python
# User: "Write the Method section describing PPO training with curriculum learning"
section = agent.write_section(
    section='method',
    context={
        'algorithm': 'PPO',
        'environment': 'gym-ocean path following',
        'curriculum': ['beginner', 'intermediate', 'advanced'],
        'key_features': ['auto_thrust', 'jonswap_waves', 'safe_rl']
    },
    style='ieee',
    max_words=2000
)

# User: "Format the benchmark results as an IEEE table"
table = agent.format_results(
    experiment_data='results/benchmark_comparison.json',
    presentation='table'
)
```

---

## Agent Collaboration Patterns

### Pattern 1: Training Pipeline
```
ConfigAgent → TrainingAgent → VisualizationAgent
```
1. ConfigAgent creates training config
2. TrainingAgent launches training
3. VisualizationAgent monitors and plots results

### Pattern 2: Research to Implementation
```
ArXivMCPAgent → NavigationAgent → TrainingAgent → PaperWritingAgent
```
1. ArXivMCPAgent finds relevant algorithm
2. NavigationAgent implements the method
3. TrainingAgent runs experiments
4. PaperWritingAgent documents results

### Pattern 3: Environment Design
```
OceanEnvironmentAgent → ConfigAgent → TrainingAgent → VisualizationAgent
```
1. OceanEnvironmentAgent designs scenario
2. ConfigAgent creates config
3. TrainingAgent tests agent
4. VisualizationAgent analyzes performance

### Pattern 4: Vehicle Development
```
ArXivMCPAgent → VehicleDynamicsAgent → TrainingAgent → PaperWritingAgent
```
1. ArXivMCPAgent finds vehicle models
2. VehicleDynamicsAgent implements dynamics
3. TrainingAgent validates in simulation
4. PaperWritingAgent documents new model

---

## Implementation Strategy

### Phase 1: Core Agents (Week 1-2)
- TrainingAgent
- ConfigAgent
- VisualizationAgent

### Phase 2: Research Agents (Week 3-4)
- ArXivMCPAgent
- PaperWritingAgent

### Phase 3: Advanced Agents (Week 5-6)
- NavigationAgent
- VehicleDynamicsAgent
- OceanEnvironmentAgent

---

## Technology Stack

**Agent Framework**: Claude Agent SDK
```python
from claude_agent import Agent, Tool, AgentRunner

training_agent = Agent(
    name="training_agent",
    description="RL training orchestration",
    tools=[bash_tool, read_tool, edit_tool],
    model="claude-sonnet-4-5"
)
```

**MCP Integration** (for ArXiv):
```json
{
  "mcpServers": {
    "arxiv": {
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-arxiv"]
    }
  }
}
```

**Tool Requirements**:
- Bash execution
- File I/O (Read, Write, Edit)
- Pattern matching (Glob, Grep)
- Web access (WebFetch, WebSearch)

---

## Configuration Files

Each agent will have a config file in `agents/config/`:

```yaml
# agents/config/training_agent.yaml
name: training_agent
model: claude-sonnet-4-5
system_prompt: |
  You are an RL training expert for underwater robotics...
tools:
  - bash
  - read
  - write
  - edit
  - glob
  - grep
memory:
  enabled: true
  max_history: 100
auto_approve_commands:
  - pytest
  - python baselines/train.py
  - tensorboard
```

---

## Testing Strategy

Each agent should have:
1. **Unit tests**: Test individual functions
2. **Integration tests**: Test agent workflows
3. **E2E tests**: Test multi-agent collaboration

```python
# tests/agents/test_training_agent.py
def test_start_training():
    agent = TrainingAgent()
    job_id = agent.start_training(
        task='path_following',
        algorithm='ppo',
        config='path_following/curriculum/beginner'
    )
    assert job_id is not None
    assert agent.get_status(job_id)['state'] == 'running'
```

---

## Next Steps

1. **Implement agent base classes** in `gym_ocean/agents/`
2. **Create agent configs** in `agents/config/`
3. **Build MCP server** for ArXiv integration
4. **Develop agent CLI** for standalone usage
5. **Write agent documentation** in `documents/guides/`

---

## References

- [Claude Agent SDK](https://docs.anthropic.com/en/docs/agents)
- [Model Context Protocol](https://modelcontextprotocol.io/)
- [ArXiv API](https://arxiv.org/help/api)
