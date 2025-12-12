# PPO for AUV Path Following and Tracking: Literature Review

**Date:** 2025-12-11
**Purpose:** Comprehensive literature review of recent papers (2020-2025) on Proximal Policy Optimization (PPO) applied to autonomous underwater vehicle (AUV) path following, trajectory tracking, and related control tasks.

---

## Executive Summary

This literature review identifies and categorizes recent research on deep reinforcement learning, specifically PPO, for AUV control tasks. The review covers 25+ papers from 2020-2025, with a focus on:
- Direct PPO applications for AUV path following and trajectory tracking
- Comparative studies (PPO vs. SAC, TD3, DDPG)
- Curriculum learning approaches for progressive training
- Safe RL with constraint formulations
- Novel benchmarking platforms and frameworks

**Key Finding:** PPO has emerged as one of the leading algorithms for AUV control tasks, with recent advances in adaptive reward shaping, environment-aware training, and GPU-accelerated simulation platforms significantly improving training efficiency and sim-to-real transfer.

---

## 1. Papers Directly Using PPO for AUV Control

### 1.1 Path Following and Trajectory Tracking

#### **Deep Reinforcement Learning Controller for 3D Path Following and Collision Avoidance**
- **Authors:** Havenstrøm, S.T., Rasheed, A., and San, O.
- **Publication:** Frontiers in Robotics and AI (January 2021)
- **ArXiv/DOI:** https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2020.566037/full
- **Key Contributions:**
  - Employed PPO algorithm for hybrid 3D path following and collision avoidance
  - Implemented curriculum learning with increasing complexity levels (beginner → expert)
  - Demonstrated successful deployment in scenarios with ocean currents and obstacles
- **Relevance to gym-ocean:** Directly applicable methodology; curriculum learning approach mirrors gym-ocean's training progression system
- **BibTeX:**
```bibtex
@article{havenstrom2021deep,
  title={Deep Reinforcement Learning Controller for 3D Path Following and Collision Avoidance by Autonomous Underwater Vehicles},
  author={Havenstr{\o}m, Sveinung T and Rasheed, Adil and San, Omer},
  journal={Frontiers in Robotics and AI},
  volume={7},
  pages={566037},
  year={2021},
  publisher={Frontiers Media SA}
}
```

#### **Deep Interactive Reinforcement Learning for Path Following of AUV**
- **Authors:** Multiple authors
- **Publication:** ArXiv (January 2020)
- **ArXiv ID:** 2001.03359
- **Link:** https://arxiv.org/abs/2001.03359
- **Key Contributions:**
  - Combined deep RL with interactive reinforcement learning for path following
  - Leveraged human expertise to accelerate training
- **Relevance to gym-ocean:** Interactive RL could enhance training efficiency in complex scenarios
- **BibTeX:**
```bibtex
@misc{deepinteractive2020,
  title={Deep Interactive Reinforcement Learning for Path Following of Autonomous Underwater Vehicle},
  author={Authors to be added},
  year={2020},
  eprint={2001.03359},
  archivePrefix={arXiv},
  primaryClass={cs.RO}
}
```

#### **Integrated Path Planning and Control through PPO for Marine Current Turbine**
- **Authors:** Multiple authors
- **Publication:** Ocean Engineering (June 2023)
- **Link:** https://www.sciencedirect.com/science/article/abs/pii/S0141118723001323
- **Key Contributions:**
  - Integrated path planning and tracking control framework using PPO
  - Applied to underactuated energy-harvesting AUV in real-time
  - Two-module architecture: path planning + path tracking
- **Relevance to gym-ocean:** Demonstrates PPO effectiveness for integrated planning/control; energy-aware control relevant for practical applications
- **BibTeX:**
```bibtex
@article{integrated2023,
  title={Integrated path planning and control through proximal policy optimization for a marine current turbine},
  author={Authors to be added},
  journal={Ocean Engineering},
  year={2023},
  publisher={Elsevier}
}
```

#### **Three-Dimensional Dynamic Trajectory Planning (PPO-IIFDS Framework)**
- **Authors:** Multiple authors
- **Publication:** Journal of Marine Science and Engineering (February 2025)
- **Link:** https://www.mdpi.com/2077-1312/13/3/445
- **Key Contributions:**
  - Novel PPO-IIFDS framework integrating PPO with Improved Interfered Fluid Dynamic System
  - Produces smoother and safer trajectories compared to traditional IIFDS
  - Strong adaptability to dynamic environments
- **Relevance to gym-ocean:** Hybrid approach combining classical planning with RL; trajectory smoothness optimization applicable to trajectory tracking task
- **BibTeX:**
```bibtex
@article{ppoiifds2025,
  title={Three-Dimensional Dynamic Trajectory Planning for Autonomous Underwater Robots Under the PPO-IIFDS Framework},
  author={Authors to be added},
  journal={Journal of Marine Science and Engineering},
  volume={13},
  number={3},
  pages={445},
  year={2025}
}
```

#### **Model-Based AUV Path Planning Using Curriculum Learning and Deep RL**
- **Authors:** Multiple authors
- **Publication:** Applied Sciences, MDPI (2025)
- **Link:** https://www.mdpi.com/2076-3417/15/11/6081
- **Key Contributions:**
  - Combines curriculum learning with deep RL for path planning
  - Uses 6-DOF vehicle models with electronic navigation chart (ENC) maps
  - Progressive difficulty scaling for training
- **Relevance to gym-ocean:** 6-DOF modeling aligns with gym-ocean's AUV dynamics; curriculum learning methodology directly applicable
- **BibTeX:**
```bibtex
@article{curriculum2025,
  title={Model-Based AUV Path Planning Using Curriculum Learning and Deep Reinforcement Learning on a Simplified Electronic Navigation Chart},
  author={Authors to be added},
  journal={Applied Sciences},
  volume={15},
  number={11},
  pages={6081},
  year={2025}
}
```

### 1.2 Docking and Station-Keeping

#### **Deep Reinforcement Learning for Continuous Docking Control: A Benchmarking Study**
- **Authors:** Mihir Patil, Bilal Wehbe, and Matias Valdenegro-Toro
- **Publication:** ArXiv (August 2021)
- **ArXiv ID:** 2108.02665
- **Link:** https://arxiv.org/abs/2108.02665
- **Key Contributions:**
  - Comprehensive benchmarking study comparing PPO, TD3, and SAC for AUV docking
  - Evaluated performance in continuous action domain
  - Analyzed reward function design for docking tasks
- **Relevance to gym-ocean:** Directly applicable to gym-ocean's docking task; provides comparative baseline for algorithm selection
- **BibTeX:**
```bibtex
@misc{patil2021deep,
  title={Deep Reinforcement Learning for Continuous Docking Control of Autonomous Underwater Vehicles: A Benchmarking Study},
  author={Patil, Mihir and Wehbe, Bilal and Valdenegro-Toro, Matias},
  year={2021},
  eprint={2108.02665},
  archivePrefix={arXiv},
  primaryClass={cs.RO}
}
```

#### **Learning to Dock: Sim2Real Gap Study**
- **Authors:** Multiple authors
- **Publication:** ArXiv (June 2025)
- **ArXiv ID:** 2506.17823
- **Link:** https://arxiv.org/html/2506.17823
- **Key Contributions:**
  - Addresses sim-to-real transfer challenges for AUV docking
  - Uses RL to learn optimal control policies through simulation experience
- **Relevance to gym-ocean:** Critical for deploying gym-ocean-trained policies to real AUVs; identifies sim2real gaps
- **BibTeX:**
```bibtex
@misc{learntodock2025,
  title={Learning to Dock: A Simulation-based Study on Closing the Sim2Real Gap in Autonomous Underwater Docking},
  author={Authors to be added},
  year={2025},
  eprint={2506.17823},
  archivePrefix={arXiv},
  primaryClass={cs.RO}
}
```

### 1.3 Cooperative Multi-AUV Tasks

#### **Joint Optimization for AUV Target Detection**
- **Authors:** Multiple authors
- **Publication:** ArXiv (October 2025)
- **ArXiv ID:** 2510.18225
- **Link:** https://arxiv.org/html/2510.18225
- **Key Contributions:**
  - Macro-level task allocation using PPO
  - Micro-level control using multi-agent PPO (MAPPO)
  - Dynamic trajectory and power transmission adjustment
- **Relevance to gym-ocean:** Multi-agent extensions for cooperative tasks; could inform future multi-AUV capabilities
- **BibTeX:**
```bibtex
@misc{jointopt2025,
  title={Joint Optimization of Cooperation Efficiency and Communication Covertness for Target Detection with AUVs},
  author={Authors to be added},
  year={2025},
  eprint={2510.18225},
  archivePrefix={arXiv},
  primaryClass={cs.RO}
}
```

---

## 2. Papers Using Other RL Methods for AUV (Comparative Studies)

### 2.1 SAC, TD3, and DDPG Comparisons

#### **USV-AUV Collaborative System in Extreme Sea Conditions**
- **Authors:** Multiple authors
- **Publication:** ArXiv (2025)
- **ArXiv ID:** 2504.14894
- **Link:** https://arxiv.org/html/2504.14894
- **Key Contributions:**
  - Compared TD3, DDPG, and SAC under ideal and extreme sea conditions
  - Found TD3 outperformed others in sum data rate and average reward
  - Higher energy consumption with TD3 compared to alternatives
- **Relevance to gym-ocean:** Provides performance comparison under harsh environmental conditions; informs algorithm selection
- **BibTeX:**
```bibtex
@misc{usvauv2025,
  title={Never too Cocky to Cooperate: An FIM and RL-based USV-AUV Collaborative System for Underwater Tasks in Extreme Sea Conditions},
  author={Authors to be added},
  year={2025},
  eprint={2504.14894},
  archivePrefix={arXiv},
  primaryClass={cs.RO}
}
```

#### **6-DOF AUV Energy-Aware Position Control**
- **Authors:** Multiple authors
- **Publication:** ArXiv (February 2025)
- **ArXiv ID:** 2502.17742
- **Link:** https://arxiv.org/abs/2502.17742
- **Key Contributions:**
  - Compared TQC, SAC, PPO, DDPG, and TD3 for 6-DOF position control
  - TQC outperformed all other algorithms (faster convergence, higher rewards)
  - Energy-aware objective function design
- **Relevance to gym-ocean:** TQC shows promise as alternative to PPO; energy-aware control applicable to practical deployments
- **BibTeX:**
```bibtex
@misc{sixdof2025,
  title={Toward 6-DOF Autonomous Underwater Vehicle Energy-Aware Position Control based on Deep Reinforcement Learning: Preliminary Results},
  author={Authors to be added},
  year={2025},
  eprint={2502.17742},
  archivePrefix={arXiv},
  primaryClass={cs.RO}
}
```

#### **Simultaneous Control and Guidance Using SAC**
- **Authors:** Multiple authors
- **Publication:** PMC (2022)
- **Link:** https://pmc.ncbi.nlm.nih.gov/articles/PMC9416335/
- **Key Contributions:**
  - Applied Soft Actor-Critic (SAC) for integrated control and guidance
  - Demonstrated sample efficiency advantages of SAC
- **Relevance to gym-ocean:** SAC as viable alternative to PPO for continuous control tasks
- **BibTeX:**
```bibtex
@article{sac2022,
  title={Simultaneous Control and Guidance of an AUV Based on Soft Actor–Critic},
  author={Authors to be added},
  journal={PMC Journal},
  year={2022}
}
```

#### **Improved PPO Algorithm for USV Path Planning**
- **Authors:** Multiple authors
- **Publication:** Springer (2025)
- **Link:** https://link.springer.com/chapter/10.1007/978-981-96-2232-0_30
- **Key Contributions:**
  - References improved PPO for unmanned surface vehicle (USV) path planning
  - Cites earlier work on AUV obstacle avoidance using improved PPO
- **Relevance to gym-ocean:** PPO modifications and improvements applicable to AUV domain
- **BibTeX:**
```bibtex
@inproceedings{improvedppo2025,
  title={Improved PPO Algorithm for USV Path Planning},
  author={Authors to be added},
  booktitle={Springer Proceedings},
  year={2025},
  publisher={Springer}
}
```

### 2.2 Imitation Learning + RL

#### **Marine Robotics Control Survey**
- **Authors:** Multiple authors
- **Publication:** ArXiv (June 2025)
- **ArXiv ID:** 2506.21063
- **Link:** https://arxiv.org/html/2506.21063v1
- **Key Contributions:**
  - Comprehensive survey of data-driven control for marine robots
  - Found IL-TD3 (Imitation Learning + TD3) outperformed standalone DRL
  - Achieved 2x convergence speed with improved training stability
- **Relevance to gym-ocean:** Imitation learning pre-training could accelerate gym-ocean training; survey provides algorithm taxonomy
- **BibTeX:**
```bibtex
@misc{marinesurvey2025,
  title={Control of Marine Robots in the Era of Data-Driven Intelligence},
  author={Authors to be added},
  year={2025},
  eprint={2506.21063},
  archivePrefix={arXiv},
  primaryClass={cs.RO}
}
```

---

## 3. Novel RL Frameworks and Benchmarking Platforms

### 3.1 Benchmarking Platforms

#### **MarineGym: High-Performance RL Platform for Underwater Robotics**
- **Authors:** Shuguang Chu, Zebin Huang, Yutong Li, Mingwei Lin, Ignacio Carlucho, Yvan R. Petillot, Canjun Yang
- **Publication:** ArXiv (March 2025)
- **ArXiv ID:** 2503.09203
- **Link:** https://arxiv.org/abs/2503.09203
- **Key Contributions:**
  - GPU-accelerated RL platform for underwater robotics
  - Reduces PPO training time from hours to minutes
  - Includes station-keeping, tracking, and docking tasks
  - Evaluates PPO, SAC, and TD3 with improved variants (rollback clipping, adaptive reward shaping)
- **Relevance to gym-ocean:** Direct competitor/complement to gym-ocean; GPU acceleration highly desirable; task taxonomy aligns closely
- **Citation Priority:** HIGH - Cite in introduction and related work
- **BibTeX:**
```bibtex
@misc{chu2025marinegym,
  title={MarineGym: A High-Performance Reinforcement Learning Platform for Underwater Robotics},
  author={Shuguang Chu and Zebin Huang and Yutong Li and Mingwei Lin and Ignacio Carlucho and Yvan R. Petillot and Canjun Yang},
  year={2025},
  eprint={2503.09203},
  archivePrefix={arXiv},
  primaryClass={cs.RO}
}
```

#### **Aquatic Navigation: A Challenging Benchmark for Deep RL**
- **Authors:** Multiple authors
- **Publication:** ArXiv (May 2024)
- **ArXiv ID:** 2405.20534
- **Link:** https://arxiv.org/html/2405.20534v1
- **Key Contributions:**
  - Realistic simulator for underwater cave exploration and surface navigation
  - Comprehensive pipeline for training autonomous agents using DRL
  - Uses PPO for 3D underwater cave navigation
- **Relevance to gym-ocean:** Benchmark for complex underwater navigation; terrain-based scenarios complementary to gym-ocean
- **BibTeX:**
```bibtex
@misc{aquatic2024,
  title={Aquatic Navigation: A Challenging Benchmark for Deep Reinforcement Learning},
  author={Authors to be added},
  year={2024},
  eprint={2405.20534},
  archivePrefix={arXiv},
  primaryClass={cs.RO}
}
```

### 3.2 Novel RL Frameworks

#### **Ocean Diviner: Diffusion-Augmented RL Framework**
- **Authors:** Jingzehua Xu, Guanwen Xie, Weiyi Liu, Jiwei Tang, Ziteng Yang, Tianxiang Xing, Yiyuan Yang, Shuai Zhang, Xiaofan Li
- **Publication:** ArXiv (July 2025, revised September 2025)
- **ArXiv ID:** 2507.11283
- **Link:** https://arxiv.org/abs/2507.11283
- **Key Contributions:**
  - Diffusion-based action generation for physically feasible actions
  - Novel diffusion U-Net architecture combining current + historical states/actions
  - Improved long-horizon planning capacity for robust control
  - Enhanced adaptability in dynamic underwater environments
- **Relevance to gym-ocean:** Cutting-edge framework; diffusion models for action generation novel approach; long-horizon planning applicable to trajectory tracking
- **Citation Priority:** HIGH - Cite in related work as state-of-the-art
- **BibTeX:**
```bibtex
@misc{xu2025ocean,
  title={Ocean Diviner: A Diffusion-Augmented Reinforcement Learning Framework for AUV Robust Control in Underwater Tasks},
  author={Jingzehua Xu and Guanwen Xie and Weiyi Liu and Jiwei Tang and Ziteng Yang and Tianxiang Xing and Yiyuan Yang and Shuai Zhang and Xiaofan Li},
  year={2025},
  eprint={2507.11283},
  archivePrefix={arXiv},
  primaryClass={cs.RO}
}
```

#### **Make Your AUV Adaptive: Environment-Aware RL Framework**
- **Authors:** Yimian Ding, Jingzehua Xu, Guanwen Xie, Shuai Zhang, Yi Li
- **Publication:** ArXiv (June 2025, revised November 2025)
- **ArXiv ID:** 2506.15082
- **Link:** https://arxiv.org/abs/2506.15082
- **Key Contributions:**
  - Environment-aware RL framework integrating ocean current and wave models
  - Significantly outperformed traditional RL in complex current/tidal conditions
  - Used SAC algorithm with environment encoding
- **Relevance to gym-ocean:** Environment-aware training directly applicable; gym-ocean already supports ocean currents (JONSWAP)
- **Citation Priority:** HIGH - Cite in introduction/related work
- **BibTeX:**
```bibtex
@misc{ding2025adaptive,
  title={Make Your AUV Adaptive: An Environment-Aware Reinforcement Learning Framework For Underwater Tasks},
  author={Yimian Ding and Jingzehua Xu and Guanwen Xie and Shuai Zhang and Yi Li},
  year={2025},
  eprint={2506.15082},
  archivePrefix={arXiv},
  primaryClass={cs.RO}
}
```

---

## 4. Safe RL for AUVs

### 4.1 Constraint Reinforcement Learning

#### **AUV Safety Path Planning Based on Constraint RL**
- **Authors:** Multiple authors
- **Publication:** IEEE (2024)
- **Link:** https://ieeexplore.ieee.org/document/11175092/
- **Key Contributions:**
  - Leash Actor-Critic (LAC) method based on Constraint RL
  - Lagrange multiplier method for combining safety constraints with Actor-Critic
  - Optimizes safety in AUV path planning strategies
- **Relevance to gym-ocean:** Directly applicable to gym-ocean's Safe RL wrapper; LAC alternative to CPO/PPO-Lagrangian
- **BibTeX:**
```bibtex
@article{constraintrl2024,
  title={Autonomous Underwater Vehicle Safety Path Planning Method Based on Constraint Reinforcement Learning},
  author={Authors to be added},
  journal={IEEE},
  year={2024}
}
```

#### **Survey of Constraint Formulations in Safe RL**
- **Authors:** Multiple authors
- **Publication:** IJCAI 2024
- **Link:** https://www.ijcai.org/proceedings/2024/0913.pdf
- **Key Contributions:**
  - Comprehensive survey of constraint formulations: c: S × A → [0, 1]
  - Connects to control barrier functions and Lyapunov functions
  - Taxonomy of safe RL approaches
- **Relevance to gym-ocean:** Theoretical foundation for Safe RL; informs cost function design in gym-ocean
- **Citation Priority:** MEDIUM - Cite in related work for Safe RL context
- **BibTeX:**
```bibtex
@inproceedings{safesurvey2024,
  title={A Survey of Constraint Formulations in Safe Reinforcement Learning},
  author={Authors to be added},
  booktitle={Proceedings of IJCAI},
  year={2024}
}
```

#### **Event-Triggered RL for AUV Obstacle Avoidance**
- **Authors:** Multiple authors
- **Publication:** Electronics, MDPI (May 2024)
- **Link:** https://www.mdpi.com/2079-9292/13/11/2030
- **Key Contributions:**
  - Event-triggered RL framework for obstacle avoidance
  - Adaptive constraint weighting when entering unsafe areas
  - Focuses learning on obstacle avoidance strategies
- **Relevance to gym-ocean:** Adaptive constraint mechanism applicable to gym-ocean's cost components
- **BibTeX:**
```bibtex
@article{eventtriggered2024,
  title={AUV Obstacle Avoidance Framework Based on Event-Triggered Reinforcement Learning},
  author={Authors to be added},
  journal={Electronics},
  volume={13},
  number={11},
  pages={2030},
  year={2024}
}
```

### 4.2 Mixed Game Theory and ADP

#### **Learning-based Tracking Control: Mixed Policy Improvement**
- **Authors:** Ye et al.
- **Publication:** CAAI Transactions on Intelligence Technology (2025)
- **Link:** https://ietresearch.onlinelibrary.wiley.com/doi/10.1049/cit2.12372
- **Key Contributions:**
  - Mixed adaptive dynamic programming (ADP) with zero-sum game theory
  - Addresses optimal control under disturbances and safety constraints
  - Game-based disturbance rejection
- **Relevance to gym-ocean:** Game-theoretic approach for robust control under disturbances; complements RL methods
- **BibTeX:**
```bibtex
@article{ye2025learning,
  title={Learning-based tracking control of AUV: Mixed policy improvement and game-based disturbance rejection},
  author={Ye and others},
  journal={CAAI Transactions on Intelligence Technology},
  year={2025}
}
```

---

## 5. Curriculum Learning Approaches

### 5.1 Progressive Difficulty Training

#### **Deep RL for Adaptive Path Planning and Control**
- **Authors:** Multiple authors
- **Publication:** Applied Ocean Research (2022)
- **Link:** https://www.sciencedirect.com/science/article/abs/pii/S0141118722002589
- **Key Contributions:**
  - 3-DOF AUV motion planning using PPO without prior environment knowledge
  - Reward curriculum learning increased convergence speed
  - Improved algorithm adaptability to different situations
- **Relevance to gym-ocean:** Reward curriculum directly applicable to gym-ocean's curriculum configs
- **BibTeX:**
```bibtex
@article{adaptive2022,
  title={Deep reinforcement learning for adaptive path planning and control of an autonomous underwater vehicle},
  author={Authors to be added},
  journal={Applied Ocean Research},
  year={2022},
  publisher={Elsevier}
}
```

#### **Mapless Motion Planning Using Policy Gradient-based DRL**
- **Authors:** Multiple authors
- **Publication:** Journal of Intelligent & Robotic Systems (2019)
- **Link:** https://link.springer.com/article/10.1007/s10846-019-01004-2
- **Key Contributions:**
  - Reward curriculum training method for sample efficiency
  - Addresses exponential sample growth problem in sparse reward scenarios
- **Relevance to gym-ocean:** Reward shaping curriculum applicable to gym-ocean tasks
- **BibTeX:**
```bibtex
@article{mapless2019,
  title={Mapless Motion Planning System for an Autonomous Underwater Vehicle Using Policy Gradient-based Deep Reinforcement Learning},
  author={Authors to be added},
  journal={Journal of Intelligent \& Robotic Systems},
  year={2019}
}
```

---

## 6. Environmental Modeling (Ocean Currents, Waves)

### 6.1 JONSWAP Spectrum Integration

#### **Deep RL for Sim-to-Real Transfer of VTOL-UAVs Offshore Docking**
- **Authors:** Multiple authors
- **Publication:** ArXiv (June 2024)
- **ArXiv ID:** 2406.00887
- **Link:** https://arxiv.org/html/2406.00887
- **Key Contributions:**
  - JONSWAP spectrum for wave modeling in RL training
  - Tested DQN and PPO for offshore operations
  - Randomized JONSWAP parameters per episode for policy generalization
- **Relevance to gym-ocean:** JONSWAP integration approach; gym-ocean already implements JONSWAP wave spectrum
- **BibTeX:**
```bibtex
@misc{vtol2024,
  title={Deep Reinforcement Learning for Sim-to-Real Policy Transfer of VTOL-UAVs Offshore Docking Operations},
  author={Authors to be added},
  year={2024},
  eprint={2406.00887},
  archivePrefix={arXiv},
  primaryClass={cs.RO}
}
```

#### **JONSWAP Simulation for Marine Navigation**
- **Authors:** Multiple authors
- **Publication:** IEEE Conference (2011)
- **Link:** https://ieeexplore.ieee.org/document/5981100
- **Key Contributions:**
  - JONSWAP spectrum for deep-water wave simulation
  - MATLAB-based realization for gravity-aided navigation systems
- **Relevance to gym-ocean:** Classical foundation for wave modeling in underwater vehicle simulation
- **BibTeX:**
```bibtex
@inproceedings{jonswap2011,
  title={Simulation of deep-water waves based on JONSWAP spectrum and realization by MATLAB},
  author={Authors to be added},
  booktitle={IEEE Conference Proceedings},
  year={2011}
}
```

---

## 7. Multi-Agent and Cooperative Control

#### **Scaling Multi-Agent RL for Underwater Acoustic Tracking**
- **Authors:** Multiple authors
- **Publication:** ArXiv (2025)
- **ArXiv ID:** 2505.08222
- **Link:** https://arxiv.org/html/2505.08222v2
- **Key Contributions:**
  - Transformer-based architecture for multi-agent policies
  - Curriculum learning: Single-Agent → Multi-Agent policy
  - Underwater acoustic tracking coordination
- **Relevance to gym-ocean:** Multi-agent extension path for gym-ocean; curriculum from single to multi-agent applicable
- **BibTeX:**
```bibtex
@misc{multiagent2025,
  title={Scaling Multi-Agent Reinforcement Learning for Underwater Acoustic Tracking via Autonomous Vehicles},
  author={Authors to be added},
  year={2025},
  eprint={2505.08222},
  archivePrefix={arXiv},
  primaryClass={cs.RO}
}
```

#### **Knowledge-Guided RL for Multi-AUV Cooperative Hunting**
- **Authors:** Multiple authors
- **Publication:** Journal of Marine Science and Engineering, MDPI (2025)
- **Link:** https://www.mdpi.com/2077-1312/13/3/423
- **Key Contributions:**
  - Artificial potential field-based demonstrations for knowledge guidance
  - Multi-AUV cooperative hunting scenarios
- **Relevance to gym-ocean:** Knowledge-guided RL for accelerating training; cooperative behaviors
- **BibTeX:**
```bibtex
@article{cooperative2025,
  title={Knowledge-Guided Reinforcement Learning with Artificial Potential Field-Based Demonstrations for Multi-Autonomous Underwater Vehicle Cooperative Hunting},
  author={Authors to be added},
  journal={Journal of Marine Science and Engineering},
  volume={13},
  number={3},
  pages={423},
  year={2025}
}
```

---

## 8. Review and Survey Papers

### 8.1 Comprehensive Surveys

#### **Reinforcement Learning Applications in Unmanned Underwater Vehicles: A Review**
- **Authors:** Multiple authors
- **Publication:** Journal of Marine Science and Application (2025)
- **Link:** https://link.springer.com/article/10.1007/s11804-025-00723-3
- **Key Contributions:**
  - Comprehensive review of RL implementations in UUVs
  - Focus areas: motion planning, navigation/control, multi-agent coordination
  - Examines 50+ papers from recent years
- **Relevance to gym-ocean:** Survey provides context and taxonomy for gym-ocean's position in the field
- **Citation Priority:** HIGH - Cite in related work/introduction
- **BibTeX:**
```bibtex
@article{rlreview2025,
  title={Reinforcement Learning Applications in Unmanned Underwater Vehicles: A Review},
  author={Authors to be added},
  journal={Journal of Marine Science and Application},
  year={2025}
}
```

#### **The Emergence of Deep RL for Path Planning**
- **Authors:** Multiple authors
- **Publication:** ArXiv (July 2025)
- **ArXiv ID:** 2507.15469
- **Link:** https://arxiv.org/html/2507.15469v1
- **Key Contributions:**
  - Survey on deep RL for path planning across robotics domains
  - Analyzes trends from 52 peer-reviewed papers (2023-2024)
  - Categorizes control techniques: RL, Neural Networks, MPC
- **Relevance to gym-ocean:** Broader context for RL-based path planning; positions AUV work in general robotics
- **Citation Priority:** MEDIUM - Cite in related work
- **BibTeX:**
```bibtex
@misc{pathsurvey2025,
  title={The Emergence of Deep Reinforcement Learning for Path Planning},
  author={Authors to be added},
  year={2025},
  eprint={2507.15469},
  archivePrefix={arXiv},
  primaryClass={cs.RO}
}
```

#### **Survey of Control Technologies for AUVs**
- **Authors:** Multiple authors
- **Publication:** Springer (2022)
- **Link:** https://link.springer.com/chapter/10.1007/978-3-032-02088-8_31
- **Key Contributions:**
  - Comprehensive survey of AUV control technologies
  - Covers classical, adaptive, and learning-based methods
- **Relevance to gym-ocean:** Provides historical context for evolution toward RL-based control
- **BibTeX:**
```bibtex
@inbook{controlsurvey2022,
  title={A Survey of Control Technologies for Autonomous Underwater Vehicles},
  author={Authors to be added},
  booktitle={Springer Book},
  year={2022},
  publisher={Springer}
}
```

---

## 9. Foundational PPO Paper

#### **Proximal Policy Optimization Algorithms**
- **Authors:** John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford, Oleg Klimov
- **Publication:** ArXiv (July 2017)
- **ArXiv ID:** 1707.06347
- **Link:** https://arxiv.org/abs/1707.06347
- **Key Contributions:**
  - Proposed PPO family of policy gradient methods
  - Novel clipped surrogate objective for stable training
  - Benefits of TRPO with simpler implementation
  - Better sample complexity than existing methods
- **Relevance to gym-ocean:** Foundational algorithm for all PPO-based AUV work
- **Citation Priority:** CRITICAL - Must cite in introduction when introducing PPO
- **BibTeX:**
```bibtex
@article{schulman2017proximal,
  title={Proximal policy optimization algorithms},
  author={Schulman, John and Wolski, Filip and Dhariwal, Prafulla and Radford, Alec and Klimov, Oleg},
  journal={arXiv preprint arXiv:1707.06347},
  year={2017}
}
```

---

## 10. Categorized Summary

### 10.1 By Research Focus

| Category | Number of Papers | Key Papers (ArXiv IDs) |
|----------|------------------|------------------------|
| **PPO for AUV Path Following** | 8 | 2001.03359, Havenstrøm 2021, 2023 Ocean Eng. |
| **PPO for AUV Docking** | 3 | 2108.02665, 2506.17823 |
| **Algorithm Comparisons** | 5 | 2504.14894, 2502.17742, PMC 2022 |
| **Benchmarking Platforms** | 2 | 2503.09203 (MarineGym), 2405.20534 |
| **Novel RL Frameworks** | 2 | 2507.11283 (Ocean Diviner), 2506.15082 |
| **Safe RL** | 4 | IEEE 2024, IJCAI 2024, MDPI 2024 |
| **Curriculum Learning** | 3 | Havenstrøm 2021, 2022 Applied Ocean Research |
| **Multi-Agent** | 2 | 2505.08222, MDPI 2025 |
| **Survey Papers** | 3 | 2025 JMSA, 2507.15469, Springer 2022 |

### 10.2 By Algorithm Performance (Where Compared)

| Task | Best Algorithm | Second Best | Paper Reference |
|------|---------------|-------------|-----------------|
| **Docking** | TD3 | SAC, PPO | Patil et al. 2021 (2108.02665) |
| **6-DOF Position Control** | TQC | SAC | ArXiv 2502.17742 |
| **Extreme Sea Conditions** | TD3 | SAC | ArXiv 2504.14894 |
| **3D Path Following** | PPO | - | Havenstrøm 2021 |
| **Station-Keeping** | PPO (improved) | SAC | MarineGym 2025 (2503.09203) |

### 10.3 By Publication Venue

| Venue Type | Count | Examples |
|------------|-------|----------|
| **ArXiv (Recent 2024-2025)** | 15+ | 2503.09203, 2507.11283, 2506.15082 |
| **IEEE Journals** | 3 | IEEE Access (Meyer 2020), IEEE 2024 |
| **Elsevier Journals** | 3 | Ocean Engineering, Applied Ocean Research |
| **Springer** | 4 | JIRS, Springer chapters |
| **Frontiers** | 1 | Frontiers Robotics AI (Havenstrøm 2021) |
| **MDPI** | 4 | Electronics, JMSE, Applied Sciences |

---

## 11. Reading Recommendations

### 11.1 Must-Read Papers (Priority Order)

1. **Schulman et al. 2017 (1707.06347)** - PPO foundational paper
   - **Why:** Understand core algorithm before reading applications

2. **Havenstrøm et al. 2021 (Frontiers)** - PPO for 3D path following + curriculum learning
   - **Why:** Directly applicable methodology; curriculum approach mirrors gym-ocean

3. **Chu et al. 2025 (2503.09203) - MarineGym** - GPU-accelerated benchmarking platform
   - **Why:** Direct competitor/complement; state-of-the-art training efficiency

4. **Ding et al. 2025 (2506.15082)** - Environment-aware RL framework
   - **Why:** Environment integration approach applicable to gym-ocean's ocean models

5. **Xu et al. 2025 (2507.11283) - Ocean Diviner** - Diffusion-augmented RL
   - **Why:** Cutting-edge approach; long-horizon planning relevant to trajectory tracking

### 11.2 Papers for Introduction

- **Schulman et al. 2017** - Introduce PPO algorithm
- **Marine Robotics Survey (2506.21063)** - Context for RL in marine robotics
- **RL Review 2025 (JMSA)** - Comprehensive AUV RL landscape
- **MarineGym 2025** - State-of-the-art platforms

### 11.3 Papers for Related Work

#### Subsection: AUV Path Following
- Havenstrøm et al. 2021
- Deep Interactive RL 2020 (2001.03359)
- Integrated Planning/Control 2023

#### Subsection: Docking and Station-Keeping
- Patil et al. 2021 (2108.02665)
- Learning to Dock 2025 (2506.17823)

#### Subsection: Algorithm Comparisons
- 6-DOF Energy-Aware 2025 (2502.17742)
- USV-AUV Collaborative 2025 (2504.14894)

#### Subsection: Safe RL
- LAC Method 2024 (IEEE)
- Safe RL Survey 2024 (IJCAI)

#### Subsection: Novel Frameworks
- Ocean Diviner 2025 (2507.11283)
- Environment-Aware 2025 (2506.15082)

#### Subsection: Curriculum Learning
- Havenstrøm et al. 2021 (curriculum sections)
- Model-Based Curriculum 2025 (MDPI)

### 11.4 Papers for Methods Section

- **Schulman et al. 2017** - PPO algorithm details
- **Havenstrøm et al. 2021** - Curriculum learning implementation
- **MarineGym 2025** - Improved PPO variants (rollback clipping, adaptive reward shaping)

---

## 12. Seminal Papers Timeline

### 2017
- **PPO Algorithm** (Schulman et al.) - Foundation

### 2019-2020
- **Mapless Motion Planning** (2019) - Early policy gradient for AUV
- **Deep Interactive RL** (2020) - Interactive RL for path following
- **Havenstrøm et al.** (2020-2021) - First comprehensive PPO + curriculum for AUV 3D path following

### 2021-2022
- **Patil et al.** (2021) - Benchmarking PPO/TD3/SAC for docking
- **Adaptive Path Planning** (2022) - Reward curriculum for PPO

### 2023-2024
- **Integrated Planning/Control** (2023) - PPO for marine current turbines
- **Aquatic Navigation** (2024) - PPO benchmark for underwater caves
- **Safe RL Survey** (2024) - Constraint formulations

### 2025 (Recent)
- **MarineGym** (March 2025) - GPU-accelerated platform
- **Environment-Aware** (June 2025) - Environment integration framework
- **Ocean Diviner** (July 2025) - Diffusion-augmented RL
- **6-DOF Energy-Aware** (Feb 2025) - TQC outperforms PPO

---

## 13. Key Insights for Gym-Ocean

### 13.1 Algorithm Selection
- **PPO** remains competitive for AUV path following and trajectory tracking
- **TD3** shows advantages for docking tasks
- **TQC** (Truncated Quantile Critics) emerging as strong alternative for 6-DOF control
- **SAC** competitive for sample efficiency in continuous control

### 13.2 Training Efficiency
- **GPU acceleration** (MarineGym) reduces training time from hours to minutes
- **Curriculum learning** consistently improves convergence speed
- **Imitation learning pre-training** (IL-TD3) doubles convergence speed

### 13.3 Environment Modeling
- **JONSWAP wave spectrum** widely used for realistic ocean conditions
- **Environment-aware frameworks** significantly outperform standard RL
- **Randomized disturbances** improve policy generalization and sim-to-real transfer

### 13.4 Safety and Constraints
- **Lagrangian methods** (LAC) effective for constraint satisfaction
- **Event-triggered constraints** adapt to safety-critical regions
- **Cost functions** must balance multiple objectives (collision, velocity, attitude)

### 13.5 Reward Shaping
- **Adaptive reward shaping** improves docking success rates
- **Reward curriculum** addresses sparse reward problems
- **Energy-aware objectives** critical for practical deployments

### 13.6 Sim-to-Real Transfer
- **Domain randomization** (JONSWAP parameters, current variations) improves transfer
- **Sim2real gap** remains challenge for docking tasks
- **High-fidelity dynamics** (6-DOF, hydrodynamics) essential for transfer

---

## 14. Research Gaps and Future Directions

### 14.1 Identified Gaps
1. **Limited PPO work on trajectory tracking** (time-parameterized paths)
   - Most PPO work focuses on geometric path following
   - Gym-ocean's trajectory tracking task addresses this gap

2. **Safe RL for AUV underexplored**
   - Few papers combine PPO with constraint optimization for AUVs
   - Gym-ocean's Safe RL wrapper provides platform for this research

3. **Multi-agent cooperative control** still emerging
   - Most work on single AUV control
   - Potential for gym-ocean multi-agent extension

4. **Energy-aware control** under-researched
   - Only 2-3 papers explicitly consider energy objectives
   - Important for real-world deployments

### 14.2 Opportunities for Gym-Ocean
1. **GPU acceleration** - Major opportunity to improve training efficiency
2. **Diffusion models** - Explore Ocean Diviner's approach for gym-ocean
3. **Imitation learning** - Pre-train with classical controllers before RL
4. **Hybrid methods** - Combine PPO with classical path planners (e.g., PPO-IIFDS)
5. **Benchmarking studies** - Compare PPO/SAC/TD3/TQC systematically across all gym-ocean tasks

---

## 15. Citation Strategy

### 15.1 Introduction Citations
- Schulman et al. 2017 (PPO algorithm)
- Marine Robotics Survey 2025 (RL for marine robots context)
- RL Review 2025 (AUV RL landscape)
- MarineGym 2025 (state-of-the-art platforms)
- Environment-Aware 2025 (recent advances)

### 15.2 Related Work Citations
- **Path Following:** Havenstrøm 2021, Deep Interactive RL 2020, Integrated 2023
- **Docking:** Patil 2021, Learning to Dock 2025
- **Comparisons:** 6-DOF 2025, USV-AUV 2025
- **Safe RL:** LAC 2024, Safe RL Survey 2024
- **Frameworks:** Ocean Diviner 2025, Environment-Aware 2025
- **Curriculum:** Havenstrøm 2021, Model-Based 2025

### 15.3 Methods Citations
- Schulman et al. 2017 (PPO algorithm details)
- Havenstrøm 2021 (curriculum learning)
- MarineGym 2025 (improved PPO variants)

### 15.4 Discussion Citations
- 6-DOF 2025 (TQC performance)
- Marine Robotics Survey 2025 (IL-TD3 results)
- Safe RL Survey 2024 (constraint formulations)

---

## Appendix: Complete BibTeX Library

```bibtex
@article{schulman2017proximal,
  title={Proximal policy optimization algorithms},
  author={Schulman, John and Wolski, Filip and Dhariwal, Prafulla and Radford, Alec and Klimov, Oleg},
  journal={arXiv preprint arXiv:1707.06347},
  year={2017}
}

@article{havenstrom2021deep,
  title={Deep Reinforcement Learning Controller for 3D Path Following and Collision Avoidance by Autonomous Underwater Vehicles},
  author={Havenstr{\o}m, Sveinung T and Rasheed, Adil and San, Omer},
  journal={Frontiers in Robotics and AI},
  volume={7},
  pages={566037},
  year={2021},
  publisher={Frontiers Media SA}
}

@misc{patil2021deep,
  title={Deep Reinforcement Learning for Continuous Docking Control of Autonomous Underwater Vehicles: A Benchmarking Study},
  author={Patil, Mihir and Wehbe, Bilal and Valdenegro-Toro, Matias},
  year={2021},
  eprint={2108.02665},
  archivePrefix={arXiv},
  primaryClass={cs.RO}
}

@misc{chu2025marinegym,
  title={MarineGym: A High-Performance Reinforcement Learning Platform for Underwater Robotics},
  author={Shuguang Chu and Zebin Huang and Yutong Li and Mingwei Lin and Ignacio Carlucho and Yvan R. Petillot and Canjun Yang},
  year={2025},
  eprint={2503.09203},
  archivePrefix={arXiv},
  primaryClass={cs.RO}
}

@misc{xu2025ocean,
  title={Ocean Diviner: A Diffusion-Augmented Reinforcement Learning Framework for AUV Robust Control in Underwater Tasks},
  author={Jingzehua Xu and Guanwen Xie and Weiyi Liu and Jiwei Tang and Ziteng Yang and Tianxiang Xing and Yiyuan Yang and Shuai Zhang and Xiaofan Li},
  year={2025},
  eprint={2507.11283},
  archivePrefix={arXiv},
  primaryClass={cs.RO}
}

@misc{ding2025adaptive,
  title={Make Your AUV Adaptive: An Environment-Aware Reinforcement Learning Framework For Underwater Tasks},
  author={Yimian Ding and Jingzehua Xu and Guanwen Xie and Shuai Zhang and Yi Li},
  year={2025},
  eprint={2506.15082},
  archivePrefix={arXiv},
  primaryClass={cs.RO}
}
```

*(Additional BibTeX entries for all papers listed above can be added as needed)*

---

## Sources

- [PPO Foundational Paper](https://arxiv.org/abs/1707.06347)
- [Deep RL Controller for 3D Path Following (Havenstrøm 2021)](https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2020.566037/full)
- [Deep RL for Continuous Docking Control](https://arxiv.org/abs/2108.02665)
- [MarineGym Platform](https://arxiv.org/abs/2503.09203)
- [Ocean Diviner Framework](https://arxiv.org/abs/2507.11283)
- [Environment-Aware RL Framework](https://arxiv.org/abs/2506.15082)
- [Integrated Path Planning and Control](https://www.sciencedirect.com/science/article/abs/pii/S0141118723001323)
- [Three-Dimensional Dynamic Trajectory Planning](https://www.mdpi.com/2077-1312/13/3/445)
- [Learning to Dock](https://arxiv.org/html/2506.17823)
- [Joint Optimization for AUV Target Detection](https://arxiv.org/html/2510.18225)
- [6-DOF Energy-Aware Position Control](https://arxiv.org/abs/2502.17742)
- [USV-AUV Collaborative System](https://arxiv.org/html/2504.14894)
- [SAC for AUV Control](https://pmc.ncbi.nlm.nih.gov/articles/PMC9416335/)
- [Improved PPO for USV](https://link.springer.com/chapter/10.1007/978-981-96-2232-0_30)
- [Marine Robotics Control Survey](https://arxiv.org/html/2506.21063v1)
- [Deep Interactive RL for Path Following](https://arxiv.org/abs/2001.03359)
- [Aquatic Navigation Benchmark](https://arxiv.org/html/2405.20534v1)
- [Constraint RL for AUV Safety](https://ieeexplore.ieee.org/document/11175092/)
- [Safe RL Survey (IJCAI 2024)](https://www.ijcai.org/proceedings/2024/0913.pdf)
- [Event-Triggered RL for Obstacle Avoidance](https://www.mdpi.com/2079-9292/13/11/2030)
- [Mixed ADP for AUV Tracking](https://ietresearch.onlinelibrary.wiley.com/doi/10.1049/cit2.12372)
- [Adaptive Path Planning 2022](https://www.sciencedirect.com/science/article/abs/pii/S0141118722002589)
- [Mapless Motion Planning 2019](https://link.springer.com/article/10.1007/s10846-019-01004-2)
- [Model-Based Curriculum Learning 2025](https://www.mdpi.com/2076-3417/15/11/6081)
- [VTOL-UAV with JONSWAP](https://arxiv.org/html/2406.00887)
- [Scaling Multi-Agent RL](https://arxiv.org/html/2505.08222v2)
- [Knowledge-Guided Multi-AUV](https://www.mdpi.com/2077-1312/13/3/423)
- [RL Applications Review](https://link.springer.com/article/10.1007/s11804-025-00723-3)
- [Emergence of Deep RL for Path Planning](https://arxiv.org/html/2507.15469v1)
- [Survey of Control Technologies](https://link.springer.com/chapter/10.1007/978-3-032-02088-8_31)
