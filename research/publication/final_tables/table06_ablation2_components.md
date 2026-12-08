# Ablation 2: Unconfounded Isolation of Experience Replay, Proximal Regularization, Querying, and Label Budget (5 Seeds)

| Variant | UNSW Official F1 (%) | UNSW Sudden Cov F1 (%) | UNSW Recurring F1 (%) | Recurring Forgetting (%) | Budget B |
| --- | --- | --- | --- | --- | --- |
| Full_Replay_Prox_Unc_B300 | 89.55 +/- 0.57 | 88.87 +/- 2.24 | 90.06 +/- 1.98 | 0.43 | 300 |
| No_Replay_KeepProx_B300 | 89.70 +/- 0.70 | 87.60 +/- 2.68 | 88.41 +/- 3.37 | 0.70 | 300 |
| KeepReplay_NoProx_B300 | 89.53 +/- 0.55 | 88.89 +/- 2.23 | 89.97 +/- 2.02 | 0.51 | 300 |
| NoReplay_NoProx_B300 | 89.71 +/- 0.70 | 87.59 +/- 2.67 | 88.34 +/- 3.45 | 0.59 | 300 |
| Random_Query_B300 | 89.55 +/- 0.44 | 88.54 +/- 2.40 | 89.52 +/- 2.10 | 1.15 | 300 |
| ZeroLabel_PseudoLabel | 87.64 +/- 0.92 | 69.79 +/- 24.36 | 79.42 +/- 13.71 | 1.30 | 0 |
| Budget_B100 | 88.39 +/- 0.85 | 86.76 +/- 4.75 | 88.42 +/- 3.90 | 0.66 | 100 |
| Budget_B600 | 90.46 +/- 0.45 | 89.17 +/- 2.49 | 90.20 +/- 2.01 | 0.77 | 600 |
