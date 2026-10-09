# CartPole/LunarLander Q2: compile mode and ridge (claude_made, 2026-10-08)

## Final decision

CartPole and LunarLander with heterogeneous encoders (Q2) use the standard overwrite compile of Algorithm 2 with ridge λ = 10⁻². The warm-start compile is not used. The user chose this so that the method matches the theory exactly; Theorem 2 analyzes the overwrite compile. λ = 10⁻² is set, not tuned. On the tuning seeds λ = 10⁻⁴ was better on LunarLander (133.1 vs. 106.8 over 600 episodes), and the paper says so.

The decision went through three steps on the same day: warm-start with the tuned λ = 1 (main_v3), then warm-start with λ = 10⁻², then overwrite with λ = 10⁻².

## FedQHD, LunarLander Q2 (seeds 42–46)

| Compile | Training return | Greedy return | Seeds reaching 200 |
|---|---|---|---|
| overwrite, λ = 10⁻⁴ | 132.0 ± 32.1 | 135.8 ± 44.2 | 0/5 |
| **overwrite, λ = 10⁻² (paper)** | 146.0 ± 16.3 | 163.9 ± 27.4 | 0/5 |
| warm-start, λ = 10⁻² | 193.3 ± 21.6 | 195.0 ± 27.9 | 4/5 |
| warm-start, λ = 1 | 192.6 ± 28.8 | 205.5 ± 21.7 | 5/5 |

CartPole Q2 reaches 500 under every compile. With overwrite, FedQHD stays the best non-oracle method in greedy return on LunarLander Q2 (next: Indep. QHD 151.8). In training return Indep. QHD (168.9) is higher, and in AUC FedHQL-QHD (121.5 vs. 97.1).

## Other cells rerun with overwrite, λ = 10⁻²

- **Pooled QHD, re-tuned for the overwrite compile** (user request): same protocol as the original tuning (lr {0.05, 0.1, 0.2, 0.5} × ε-decay {0.95, 0.99, 0.995}, seeds 0–2, 600 episodes, mean of the last 100 training episodes). CartPole keeps 0.5 / 0.995 (greedy 499.2 ± 1.8). LunarLander moves from 0.5 / 0.95 to 0.5 / 0.99: greedy 21.3 ± 54.4 and training 107.0 ± 75.6, against −45.0 and 76.4 before the re-tune. It improves but stays far below FedQHD; the selected lr is at the top of the grid. Runs: `tune_oracle_overwrite_lam1e-2/` (with `selection.json`) and `main_v3_overwrite_lam1e-2_pooled_retuned/`; pipeline `scripts/pipeline_retune_pooled_qhd.sh`.
- **FedQHD-GD:** not rerun. It takes gradient steps from the local readout and never reads the compile mode, so its λ = 10⁻² runs stand (LunarLander greedy 123.5).
- **Anchor ablation, LunarLander:** rollout anchors 163.9, uniform 179.9 ± 84.1, mixed 246.1 ± 8.9 (5/5 seeds reach 200). With rollout anchors the D = 5000 client has a mean coverage residual of 0.122 on visited states; uniform and mixed anchors bring it to 0. The rollout runs reproduce the main runs bit for bit.
- **Scalability (budget_v3b, 10E), heterogeneous:** CartPole reaches 500 only for N ≥ 5 (439.6 and 459.9 at N = 1, 2). LunarLander is below Independent QHD at every N (104.3 at N = 1, 159.0 at N = 10).

## Files

- Runs: `results/revision/main_v3_overwrite_lam1e-2/` (FedQHD, Pooled QHD), `anchor_ablation_overwrite_lam1e-2/`, `budget_v3b_overwrite_lam1e-2/`, and `main_v3_overwrite_lam1e-4/` for the λ comparison. Superseded warm-start runs: `main_v3_lam1e-2/`, `anchor_ablation_lam1e-2/`.
- Final tables: `results/revision/v3_5seed_final/`, built with `POOLED_SRC=<pooled_retuned>/default LEGACY_DQN=1 scripts/build_overwrite_tables.sh`. Pooled QHD comes from the re-tuned runs. Pooled DQN LunarLander Q2 is the legacy ‡ cell (user decision); FedHQL-DQN LunarLander Q1 is reported as its peak §. The earlier `v3_5seed_overwrite_lam1e-2/` holds the untuned Pooled QHD and the aicr Pooled DQN peak cell. The time table keeps the main_v3 timings, because the compile mode and λ do not change the cost and the reruns ran under a different server load.
- Pipeline: `scripts/pipeline_overwrite_lam1e-2.sh`; anchor rows: `scripts/anchor_ablation_rows.py`; scalability figure: `scripts/make_scalability_figure.py` on `results/revision/budget_v3b_merged_overwrite`.
- Paper backups and diff of this session's edits: `history/claude_made_overwrite_2026-10-08/`. The warm-start appendix draft (`paper/patches/warmstart_appendix.tex`) is no longer used.
- No wandb logging: the frozen main_v3 code does not log to wandb, and it was left unchanged for comparability.
