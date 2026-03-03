---
title: TP-SPO 可投稿主文草稿
version: 1.0.0
created: 2026-02-28
updated: 2026-02-28
author: Wang Zihao
status: draft
---

# Terrain-Predictive Safe Policy Optimization for AUV Terrain-Following Control

## Abstract

Autonomous underwater vehicle (AUV) terrain following requires maintaining high mission efficiency under strict safety constraints induced by complex seabed geometry. Existing reinforcement learning methods usually optimize long-horizon return but lack predictive risk modeling, while curriculum-based approaches may degrade under distribution shifts. We propose Terrain-Predictive Safe Policy Optimization (TP-SPO), a constrained policy optimization framework that integrates terrain-profile-based predictive cost estimation, dual critics for decoupled reward-cost value learning, and gradient-aware adaptive safety clearance. We evaluate TP-SPO on a high-fidelity AUV simulation suite with multi-level terrain difficulty and obstacle stress scenarios. Results show that TP-SPO consistently achieves the best reward across all tested environments, with statistically significant reward gains over PPO, Lagrangian PPO, and Curriculum RL baselines (paired permutation test, p < 1e-6). Ablation studies verify that removing any core module causes measurable performance degradation, with predictive cost being the most critical component. Although TP-SPO does not uniformly dominate all baselines in constraint satisfaction rate, it provides a favorable and interpretable safety-performance trade-off for terrain-following control.

## 1. Introduction

AUV terrain-following control is safety-critical: the controller must maintain forward progress while respecting minimum-clearance constraints over non-uniform seabed geometry. In contrast to planar path following, terrain-induced risk is strongly predictive: local gradient and upcoming elevation variation can rapidly increase collision probability. Therefore, methods relying only on immediate penalty signals are often insufficient for robust safety-performance balance.

Model-free deep RL methods such as PPO can learn strong policies in continuous control tasks, but safety handling is typically reduced to reward shaping. Safe RL approaches based on Lagrangian constraints provide explicit constraint optimization, yet commonly react to realized violations rather than predictive risk. Curriculum RL can stabilize early training but may suffer from policy degradation when deployment distribution differs from staged training distributions.

To address these gaps, we propose TP-SPO, which injects predictive terrain risk into constrained policy optimization. The key idea is to combine (i) predictive cost from terrain profile and gradient, (ii) dual critics for reward and cost estimation decoupling, and (iii) adaptive safety margin scaling with terrain gradient.

### Contributions

1. We propose TP-SPO, a unified safe RL framework for AUV terrain-following with predictive risk-aware constrained optimization.
2. We provide a complete validation protocol including baseline comparison, component ablation, cross-environment robustness, and statistical significance tests.
3. We show statistically significant reward improvements versus PPO, LagrangianPPO, and CurriculumRL (paired permutation test, p < 1e-6).
4. We provide an objective safety-performance interpretation: TP-SPO improves overall task utility while CSR is not universally dominant, indicating a structured trade-off rather than one-sided metric inflation.

## 2. Related Work

### 2.1 AUV terrain-following control

Classical AUV terrain-following methods are mostly model-based and rely on geometric guidance and depth/altitude control loops. They are interpretable and engineering-friendly but can be sensitive to modeling errors and disturbance mismatch in highly nonlinear underwater conditions.

### 2.2 Classical control (PID/LOS/MPC)

PID and LOS are practical and lightweight for online deployment, while MPC enables explicit multi-constraint optimization. However, under high-dimensional nonlinear uncertainty, classical methods often require intensive tuning and may struggle with broad distributional generalization.

### 2.3 RL for AUV control

Recent work applies PPO/SAC-like methods to marine vehicle control. These methods improve policy expressiveness but often treat safety as soft penalties, limiting explicit constraint guarantees.

### 2.4 Safe RL and constrained optimization

Safe RL formulates control as constrained optimization (e.g., CMDP, Lagrangian methods, CPO-like methods). Lagrangian approaches are a strong baseline for explicit constraint handling, but many implementations are reactive to observed violations and do not directly encode predictive terrain risk.

### 2.5 Curriculum RL

Curriculum learning improves optimization stability by ordering training tasks from easy to hard. In safety-critical navigation tasks, curriculum may still exhibit transfer degradation under shifted test distributions.

### 2.6 Positioning of this work

This work targets predictive risk management in terrain-following safe RL and differs from prior work by integrating predictive cost modeling, dual-critic constrained estimation, and gradient-aware adaptive safety margin within one optimization framework, with full evidence chain (main comparison + ablation + robustness + significance).

## 3. Problem Formulation and Method

### 3.1 CMDP formulation

We formulate terrain-following as a constrained Markov decision process:

$$
\mathcal{M}=(\mathcal{S},\mathcal{A},P,r,c,\gamma,d),
$$

where $r$ is task reward, $c$ is safety cost, and $d$ is the cost limit.

Optimization target:

$$
\max_{\theta} J_r(\theta)=\mathbb{E}_{\pi_\theta}\left[\sum_{t=0}^{T}\gamma^t r_t\right],
\quad
\text{s.t.}
\quad
J_c(\theta)=\mathbb{E}_{\pi_\theta}\left[\sum_{t=0}^{T}\gamma^t c_t\right]\le d.
$$

### 3.2 Predictive terrain cost

Let $\phi_t\in\mathbb{R}^{10}$ denote forward terrain profile features and $g_t=|\nabla h_t|$ denote local terrain gradient magnitude. Predictive cost estimator:

$$
\hat c_t^{\text{pred}}=f_\psi(\phi_t,g_t),
$$

with combined constraint signal:

$$
\tilde c_t=c_t+\beta\hat c_t^{\text{pred}}.
$$

### 3.3 Gradient-aware adaptive safety margin

Given base clearance $d_0$, effective margin is:

$$
d_t^{\text{eff}}=d_0(1+\alpha g_t),
$$

where $\alpha$ controls terrain sensitivity.

### 3.4 Predictive Lagrangian update with dual critics

We use reward critic $V_r$ and cost critic $V_c$ in parallel. Lagrange multiplier update:

$$
\lambda_{k+1}=\max\left(0,\lambda_k+\eta_\lambda\left(J_c+\beta\bar V_c-d\right)\right),
$$

where $\bar V_c$ is batch-mean cost value estimate.

Policy optimization objective:

$$
\max_{\theta}\;\mathbb{E}_t\left[\hat A_t^r-\lambda\hat A_t^c\right].
$$

## 4. Experimental Setup

### 4.1 Environment and scenarios

We evaluate on Gym-Ocean terrain-following tasks with four scenarios:

- L1: `terrain_following/curriculum_v2/level1_basic`
- L2: `terrain_following/curriculum_v2/level2_moderate`
- L3: `terrain_following/curriculum_v2/level3_hard`
- S4: `terrain_following/safe_rl/stage4_obstacles`

### 4.2 Baselines

- PPO (unconstrained RL)
- LagrangianPPO (safe RL baseline)
- CurriculumRL (curriculum-based route)
- TP-SPO (ours)

### 4.3 Evaluation protocol

Robustness matrix: 4 models × 4 scenarios × 20 episodes × 5 seeds. Pairing unit for statistics is `(scenario, seed)`.

### 4.4 Metrics

Reward, CSR, collision rate, cross-track error, clearance error, progress, and minimum clearance.

## 5. Results

### 5.1 Main comparison

TP-SPO achieves the highest reward in all four scenarios and ranks first in cross-scenario average reward. The aggregate ranking is:

$$
\text{TP-SPO} > \text{LagrangianPPO} > \text{PPO} > \text{CurriculumRL}.
$$

### 5.2 Statistical significance

Based on paired permutation tests over 20 paired units:

- Reward improvement of TP-SPO over all three baselines is significant ($p<10^{-6}$).
- Pairwise wins for reward are 20/20 against each baseline.

### 5.3 Ablation

Ablation confirms the necessity of all core modules. Removing predictive cost causes the largest reward drop; removing dual critic, adaptive clearance, or gradient awareness also leads to consistent degradation.

### 5.4 Mechanism analysis

Training curves of $\lambda$, cost value, and predictive cost indicate coherent coupling between predictive risk estimation and constrained policy updates, supporting the intended mechanism design.

## 6. Discussion

TP-SPO’s principal gain lies in predictive risk-aware utility optimization rather than purely minimizing one safety metric. Importantly, CSR is not uniformly better than all baselines, which indicates the method should be interpreted as improving overall safety-performance balance instead of maximizing CSR alone.

In stress scenario S4, all methods show high collision rates, suggesting a shared capability boundary under current observation-policy design. This motivates future work on stronger perception and high-risk scenario adaptation.

## 7. Limitations and Future Work

1. High-obstacle stress scenarios still expose failure modes for all compared methods.
2. Validation currently focuses on simulation; hardware-in-the-loop or field trials remain future work.
3. Current significance analysis centers on reward/CSR and can be extended with multi-metric correction procedures.

Future directions include risk-aware representation learning, tighter perception-policy integration, and real-world transfer validation.

## 8. Conclusion

We present TP-SPO for safe AUV terrain-following control, integrating predictive terrain cost, dual-critic constrained estimation, and gradient-aware adaptive safety margin. Extensive comparison, ablation, robustness, and significance analyses support that TP-SPO delivers statistically significant reward gains with an interpretable safety-performance trade-off. These results suggest TP-SPO is a practical and promising safe RL direction for terrain-following tasks in marine robotics.

---

## Appendix: Reproducibility Pointers

- Robustness summary: `safe_rl/results/robustness/20260228_160321/robustness_summary.csv`
- Significance summary: `safe_rl/results/robustness/20260228_160321/significance_summary.csv`
- Ablation summary: `evaluation_plots/terrain_following/ablation/ablation_summary.csv`
- Robustness figure: `evaluation_plots/terrain_following/robustness/robustness_reward_csr.png`
