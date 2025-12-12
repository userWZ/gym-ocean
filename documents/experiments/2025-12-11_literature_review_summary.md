# Quick Summary: PPO for AUV Literature Review

**Date:** 2025-12-11
**Full Document:** `2025-12-11_ppo_auv_literature_review.md`

---

## Top 5 Must-Read Papers

### 1. Schulman et al. 2017 - "Proximal Policy Optimization Algorithms"
- **ArXiv:** 1707.06347
- **Why:** Foundational PPO paper - must understand before reading applications
- **Key Idea:** Clipped surrogate objective for stable policy gradient training

### 2. Havenstrøm et al. 2021 - "Deep RL Controller for 3D Path Following"
- **Venue:** Frontiers in Robotics and AI
- **Why:** Directly applicable to gym-ocean; uses PPO + curriculum learning
- **Key Idea:** Progressive difficulty (beginner → expert) for training AUV path following with obstacles and currents

### 3. Chu et al. 2025 - "MarineGym"
- **ArXiv:** 2503.09203
- **Why:** State-of-the-art GPU-accelerated platform; direct competitor/complement
- **Key Idea:** Reduces PPO training from hours to minutes; includes station-keeping, tracking, docking tasks

### 4. Ding et al. 2025 - "Make Your AUV Adaptive"
- **ArXiv:** 2506.15082
- **Why:** Environment-aware RL framework applicable to gym-ocean's ocean models
- **Key Idea:** Integrating ocean currents/waves into RL significantly outperforms standard RL

### 5. Xu et al. 2025 - "Ocean Diviner"
- **ArXiv:** 2507.11283
- **Why:** Cutting-edge diffusion-augmented RL; long-horizon planning
- **Key Idea:** Diffusion models generate physically feasible actions with historical state encoding

---

## Algorithm Performance Summary

| Task | Best Algorithm | Paper Reference |
|------|---------------|-----------------|
| **Path Following** | PPO | Havenstrøm 2021 |
| **Docking** | TD3 | Patil et al. 2021 (2108.02665) |
| **6-DOF Position Control** | TQC | ArXiv 2502.17742 |
| **Extreme Conditions** | TD3 | ArXiv 2504.14894 |
| **Station-Keeping** | PPO (improved) | MarineGym 2025 |

**Takeaway:** PPO remains competitive for path following/tracking; TD3 better for docking; TQC emerging as strong alternative

---

## Key Papers by Category

### PPO for Path Following (8 papers)
- **Havenstrøm 2021** (Frontiers) - 3D path following + curriculum ⭐
- **Deep Interactive RL 2020** (2001.03359) - Interactive RL for path following
- **Integrated Planning/Control 2023** (Ocean Eng.) - Path planning + tracking
- **PPO-IIFDS 2025** (MDPI) - Hybrid PPO + fluid dynamics
- **Model-Based Curriculum 2025** (MDPI) - 6-DOF + curriculum learning
- **Adaptive Path Planning 2022** - Reward curriculum with PPO

### PPO for Docking (3 papers)
- **Patil et al. 2021** (2108.02665) - Benchmarking PPO/TD3/SAC ⭐
- **Learning to Dock 2025** (2506.17823) - Sim2real transfer

### Novel Frameworks (2 papers)
- **Ocean Diviner 2025** (2507.11283) - Diffusion-augmented RL ⭐
- **Environment-Aware 2025** (2506.15082) - Environment integration ⭐

### Safe RL (4 papers)
- **LAC Method 2024** (IEEE) - Leash Actor-Critic for constraint satisfaction
- **Safe RL Survey 2024** (IJCAI) - Comprehensive constraint formulations
- **Event-Triggered 2024** (MDPI) - Adaptive constraint weighting

### Benchmarking Platforms (2 papers)
- **MarineGym 2025** (2503.09203) - GPU-accelerated platform ⭐
- **Aquatic Navigation 2024** (2405.20534) - Underwater cave benchmark

### Survey Papers (3 papers)
- **RL Applications Review 2025** (JMSA) - Comprehensive AUV RL review ⭐
- **Marine Robotics Survey 2025** (2506.21063) - Data-driven control survey
- **Path Planning Survey 2025** (2507.15469) - Deep RL for path planning

---

## Citation Recommendations

### Introduction
1. **Schulman et al. 2017** - Introduce PPO
2. **Marine Robotics Survey 2025** - Context for RL in marine robotics
3. **RL Applications Review 2025** - AUV RL landscape
4. **MarineGym 2025** - State-of-the-art platforms

### Related Work Subsections

**Path Following:**
- Havenstrøm et al. 2021
- Deep Interactive RL 2020
- Integrated Planning/Control 2023

**Docking:**
- Patil et al. 2021
- Learning to Dock 2025

**Algorithm Comparisons:**
- 6-DOF Energy-Aware 2025
- USV-AUV Collaborative 2025

**Safe RL:**
- LAC Method 2024
- Safe RL Survey 2024

**Novel Frameworks:**
- Ocean Diviner 2025
- Environment-Aware 2025

### Methods
- Schulman et al. 2017 (PPO details)
- Havenstrøm 2021 (curriculum implementation)
- MarineGym 2025 (improved PPO variants)

---

## Key Insights for Gym-Ocean

### 1. Training Efficiency
- **GPU acceleration** (MarineGym): Hours → Minutes
- **Curriculum learning** consistently improves convergence
- **Imitation learning** pre-training doubles convergence speed

### 2. Environment Modeling
- **JONSWAP wave spectrum** widely adopted (gym-ocean ✓)
- **Environment-aware frameworks** significantly outperform standard RL
- **Domain randomization** improves sim-to-real transfer

### 3. Algorithm Selection
- **PPO:** Strong for path following/tracking (gym-ocean's choice ✓)
- **TD3:** Better for docking tasks
- **TQC:** Emerging alternative for 6-DOF control
- **SAC:** Good sample efficiency for continuous control

### 4. Safe RL
- **Lagrangian methods** effective for constraints (gym-ocean uses ✓)
- **Cost functions** should balance collision/velocity/attitude (gym-ocean ✓)
- **Event-triggered constraints** adaptive to safety-critical regions

### 5. Reward Shaping
- **Adaptive reward shaping** improves docking success
- **Reward curriculum** addresses sparse rewards
- **Energy-aware objectives** critical for real deployments

---

## Research Gaps & Opportunities

### Gaps in Literature
1. **Limited PPO for trajectory tracking** (time-parameterized)
   - Gym-ocean addresses this with trajectory tracking task ✓
2. **Safe RL for AUV underexplored**
   - Gym-ocean provides Safe RL wrapper ✓
3. **Energy-aware control** under-researched
4. **Multi-agent cooperative control** still emerging

### Opportunities for Gym-Ocean
1. ⚡ **GPU acceleration** - Major opportunity (see MarineGym)
2. 🌊 **Diffusion models** - Explore Ocean Diviner's approach
3. 🎓 **Imitation learning** - Pre-train with classical controllers
4. 🔄 **Hybrid methods** - Combine PPO with classical planners
5. 📊 **Benchmarking studies** - Systematic comparison of PPO/SAC/TD3/TQC

---

## Timeline of Seminal Papers

- **2017:** Schulman et al. - PPO algorithm
- **2019-2020:** Early policy gradient for AUV (Mapless Motion Planning, Deep Interactive RL)
- **2020-2021:** Havenstrøm et al. - PPO + curriculum for 3D path following ⭐
- **2021:** Patil et al. - Benchmarking PPO/TD3/SAC for docking
- **2022:** Adaptive path planning with reward curriculum
- **2023:** Integrated planning/control for marine vehicles
- **2024:** Aquatic Navigation benchmark, Safe RL survey
- **2025:** MarineGym (GPU platform), Ocean Diviner (diffusion RL), Environment-Aware framework

---

## Quick BibTeX (Top 5)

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
  year={2021}
}

@misc{chu2025marinegym,
  title={MarineGym: A High-Performance Reinforcement Learning Platform for Underwater Robotics},
  author={Chu, Shuguang and Huang, Zebin and Li, Yutong and Lin, Mingwei and Carlucho, Ignacio and Petillot, Yvan R and Yang, Canjun},
  year={2025},
  eprint={2503.09203},
  archivePrefix={arXiv}
}

@misc{ding2025adaptive,
  title={Make Your AUV Adaptive: An Environment-Aware Reinforcement Learning Framework For Underwater Tasks},
  author={Ding, Yimian and Xu, Jingzehua and Xie, Guanwen and Zhang, Shuai and Li, Yi},
  year={2025},
  eprint={2506.15082},
  archivePrefix={arXiv}
}

@misc{xu2025ocean,
  title={Ocean Diviner: A Diffusion-Augmented Reinforcement Learning Framework for AUV Robust Control in Underwater Tasks},
  author={Xu, Jingzehua and Xie, Guanwen and Liu, Weiyi and Tang, Jiwei and Yang, Ziteng and Xing, Tianxiang and Yang, Yiyuan and Zhang, Shuai and Li, Xiaofan},
  year={2025},
  eprint={2507.11283},
  archivePrefix={arXiv}
}
```

---

## Reading Order

### Week 1: Foundations
1. Schulman et al. 2017 (PPO algorithm)
2. Havenstrøm et al. 2021 (3D path following)

### Week 2: State-of-the-Art
3. MarineGym 2025 (platform comparison)
4. Environment-Aware 2025 (environment integration)
5. Ocean Diviner 2025 (cutting-edge framework)

### Week 3: Deep Dive
6. Patil et al. 2021 (docking benchmarking)
7. 6-DOF Energy-Aware 2025 (TQC comparison)
8. RL Applications Review 2025 (comprehensive survey)

### Week 4: Specialized Topics
9. LAC Method 2024 (Safe RL)
10. Model-Based Curriculum 2025 (curriculum learning)

---

**Total Papers Reviewed:** 25+
**ArXiv Papers:** 15+
**Publication Years:** 2017-2025
**Primary Focus:** PPO for AUV path following, tracking, docking, and station-keeping
