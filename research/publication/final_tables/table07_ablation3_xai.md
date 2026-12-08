# Ablation 3: Unconfounded 100-Flow XAI Attribution Stability, Cross-Explainer Agreement, and Faithfulness (3 Seeds)

| Scenario | Comparison | Spearman rho | Kendall tau | Centered Pearson | Top-10 Jaccard | Top-5 Del. Drop (Stat->Adap) | Runtime / 100 Flows |
| --- | --- | --- | --- | --- | --- | --- | --- |
| UNSW Official | LIME (Static vs Adapted) | 0.963 +/- 0.007 | 0.857 +/- 0.018 | 0.991 +/- 0.009 | 0.778 +/- 0.192 | 0.127 -> 0.215 | 6.47 s |
| UNSW Official | SHAP (Static vs Adapted) | 0.936 +/- 0.017 | 0.810 +/- 0.027 | 0.989 +/- 0.003 | 0.768 +/- 0.087 | 0.227 -> 0.246 | 19.11 s |
| UNSW Official | LIME vs SHAP (Adapted) | 0.412 +/- 0.206 | 0.309 +/- 0.138 | 0.443 +/- 0.084 | 0.470 +/- 0.118 | -- | -- |
| UNSW Sudden Cov | LIME (Static vs Adapted) | 0.953 +/- 0.054 | 0.862 +/- 0.086 | 0.992 +/- 0.004 | 0.768 +/- 0.087 | 0.198 -> 0.291 | 11.58 s |
| UNSW Sudden Cov | SHAP (Static vs Adapted) | 0.910 +/- 0.037 | 0.772 +/- 0.051 | 0.961 +/- 0.012 | 0.768 +/- 0.087 | 0.212 -> 0.299 | 23.38 s |
| UNSW Sudden Cov | LIME vs SHAP (Adapted) | 0.384 +/- 0.093 | 0.266 +/- 0.075 | 0.500 +/- 0.119 | 0.508 +/- 0.137 | -- | -- |
