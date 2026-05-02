# Pilot Batch 1 Audit

Verdict: `pilot_comparable_with_warnings`

This batch is suitable for candidate selection, not for formal quantitative claims.

Warnings:

- Pilot uses seed 42 and quick budgets only; no formal quantitative claim is supported.
- Hover moderate has reward improvement for AR-PPO but success_rate remains 0.0.
- TerrainFollowing moderate Res-PPO improves return but success_rate is 0.9 vs PID 1.0 and includes one obstacle collision.
- TerrainFollowing rough residual methods do not clear the PID baseline gate.
- Gate summary was recomputed from trajectory files because analyze_gating overwrote gate_correlation_summary.json on the second invocation.
