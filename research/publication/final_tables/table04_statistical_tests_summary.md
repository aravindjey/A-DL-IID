# Paired Statistical Comparisons: A-DL-IID vs. Key Baselines (10 Seeds; Full 88-Test Matrix in Supplementary CSV)

| Scenario | Baseline | Delta F1 (pp) | Hedges gz | W/T/L | t-test p | Wilcoxon p | Holm-11 p (t/W) | BH q | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CICIDS2017 Natural | Static DL-IID (INT8) | +7.66 | +2.48 | 10/0/0 | 1.24e-05 | 0.00195 | 0.0001/0.0215 | 0.0000 | Global Holm |
| CICIDS2017 Natural | Static DL-IID + GA | +14.11 | +3.04 | 10/0/0 | 2.37e-06 | 0.00195 | 0.0000/0.0215 | 0.0000 | Global Holm |
| CICIDS2017 Natural | Static XGBoost | +10.57 | +2.52 | 10/0/0 | 1.09e-05 | 0.00195 | 0.0001/0.0215 | 0.0000 | Global Holm |
| CICIDS2017 Natural | Oracle ADWIN (DL-IID) | +1.20 | +0.46 | 7/0/3 | 0.1453 | 0.13086 | 0.4358/0.3926 | 0.1908 | NS |
| CICIDS2017 Natural | Periodic K=4 (DL-IID) | +0.50 | +0.16 | 5/0/5 | 0.5943 | 0.69531 | 1.0000/1.0000 | 0.6973 | NS |
| CICIDS2017 Natural | Streaming River HAT | +0.31 | +0.09 | 6/0/4 | 0.7629 | 0.69531 | 1.0000/1.0000 | 0.8392 | NS |
| CICIDS2017 Natural | Adaptive XGBoost (Ours) | -7.63 | -1.94 | 0/0/10 | 8.66e-05 | 0.00195 | 0.0003/0.0215 | 0.0002 | Global Holm |
| CICIDS2017 Natural | Adaptive LightGBM (Ours) | -8.66 | -3.13 | 0/0/10 | 1.84e-06 | 0.00195 | 0.0000/0.0215 | 0.0000 | Global Holm |
| UNSW Official | Static DL-IID (INT8) | +4.71 | +5.92 | 10/0/0 | 7.40e-09 | 0.00195 | 0.0000/0.0215 | 0.0000 | Global Holm |
| UNSW Official | Static DL-IID + GA | +4.87 | +2.76 | 10/0/0 | 5.24e-06 | 0.00195 | 0.0000/0.0215 | 0.0000 | Global Holm |
| UNSW Official | Static XGBoost | +2.42 | +2.80 | 10/0/0 | 4.61e-06 | 0.00195 | 0.0000/0.0215 | 0.0000 | Global Holm |
| UNSW Official | Oracle ADWIN (DL-IID) | +0.00 | +0.00 | 0/10/0 | 1.0000 | 1.00000 | 1.0000/1.0000 | 1.0000 | NS |
| UNSW Official | Periodic K=4 (DL-IID) | -0.30 | -0.77 | 2/0/8 | 0.0258 | 0.01953 | 0.0517/0.0391 | 0.0392 | Holm-11 |
| UNSW Official | Streaming River HAT | +5.46 | +2.60 | 10/0/0 | 8.67e-06 | 0.00195 | 0.0000/0.0215 | 0.0000 | Global Holm |
| UNSW Official | Adaptive XGBoost (Ours) | -2.91 | -3.13 | 0/0/10 | 1.83e-06 | 0.00195 | 0.0000/0.0215 | 0.0000 | Global Holm |
| UNSW Official | Adaptive LightGBM (Ours) | -2.93 | -2.76 | 0/0/10 | 5.21e-06 | 0.00195 | 0.0000/0.0215 | 0.0000 | Global Holm |
| UNSW Pure Unseen | Static DL-IID (INT8) | +1.50 | +2.59 | 10/0/0 | 8.87e-06 | 0.00195 | 0.0001/0.0215 | 0.0000 | Global Holm |
| UNSW Pure Unseen | Static DL-IID + GA | +4.58 | +10.18 | 10/0/0 | 5.92e-11 | 0.00195 | 0.0000/0.0215 | 0.0000 | Global Holm |
| UNSW Pure Unseen | Static XGBoost | +0.10 | +0.32 | 5/0/5 | 0.3018 | 0.49219 | 0.9053/1.0000 | 0.3905 | NS |
| UNSW Pure Unseen | Oracle ADWIN (DL-IID) | +1.50 | +2.59 | 10/0/0 | 8.87e-06 | 0.00195 | 0.0001/0.0215 | 0.0000 | Global Holm |
| UNSW Pure Unseen | Periodic K=4 (DL-IID) | +0.28 | +1.14 | 8/0/2 | 0.0035 | 0.00977 | 0.0207/0.0586 | 0.0071 | Holm-11 |
| UNSW Pure Unseen | Streaming River HAT | +3.78 | +3.03 | 10/0/0 | 2.41e-06 | 0.00195 | 0.0000/0.0215 | 0.0000 | Global Holm |
| UNSW Pure Unseen | Adaptive XGBoost (Ours) | -0.04 | -0.09 | 5/0/5 | 0.7602 | 1.00000 | 1.0000/1.0000 | 0.8392 | NS |
| UNSW Pure Unseen | Adaptive LightGBM (Ours) | +0.20 | +0.57 | 7/0/3 | 0.0818 | 0.10547 | 0.3271/0.4219 | 0.1107 | NS |
| UNSW Unseen+Cov | Static DL-IID (INT8) | +3.23 | +3.45 | 10/0/0 | 8.01e-07 | 0.00195 | 0.0000/0.0215 | 0.0000 | Global Holm |
| UNSW Unseen+Cov | Static DL-IID + GA | +5.32 | +1.22 | 10/0/0 | 0.0022 | 0.00195 | 0.0156/0.0215 | 0.0053 | Holm-11 |
| UNSW Unseen+Cov | Static XGBoost | +9.17 | +0.68 | 10/0/0 | 0.0427 | 0.00195 | 0.1282/0.0215 | 0.0627 | Holm-11 |
| UNSW Unseen+Cov | Oracle ADWIN (DL-IID) | +1.17 | +1.15 | 8/2/0 | 0.0032 | 0.01172 | 0.0171/0.0391 | 0.0069 | Holm-11 |
| UNSW Unseen+Cov | Periodic K=4 (DL-IID) | +0.73 | +1.17 | 9/0/1 | 0.0029 | 0.00977 | 0.0171/0.0391 | 0.0063 | Holm-11 |
| UNSW Unseen+Cov | Streaming River HAT | +6.92 | +2.70 | 10/0/0 | 6.34e-06 | 0.00195 | 0.0001/0.0215 | 0.0000 | Global Holm |
| UNSW Unseen+Cov | Adaptive XGBoost (Ours) | +0.29 | +0.17 | 5/0/5 | 0.5816 | 0.92188 | 1.0000/1.0000 | 0.6917 | NS |
| UNSW Unseen+Cov | Adaptive LightGBM (Ours) | +0.02 | +0.01 | 6/0/4 | 0.9700 | 1.00000 | 1.0000/1.0000 | 1.0000 | NS |
| UNSW Sudden Cov | Static DL-IID (INT8) | +18.68 | +1.03 | 10/0/0 | 0.0062 | 0.00195 | 0.0560/0.0215 | 0.0114 | Holm-11 |
| UNSW Sudden Cov | Static DL-IID + GA | +32.42 | +1.14 | 10/0/0 | 0.0034 | 0.00195 | 0.0339/0.0215 | 0.0071 | Holm-11 |
| UNSW Sudden Cov | Static XGBoost | +0.59 | +0.08 | 5/0/5 | 0.7783 | 0.69531 | 1.0000/1.0000 | 0.8456 | NS |
| UNSW Sudden Cov | Oracle ADWIN (DL-IID) | +0.00 | +0.00 | 0/10/0 | 1.0000 | 1.00000 | 1.0000/1.0000 | 1.0000 | NS |
| UNSW Sudden Cov | Periodic K=4 (DL-IID) | +3.78 | +1.25 | 10/0/0 | 0.0020 | 0.00195 | 0.0215/0.0215 | 0.0048 | Holm-11 |
| UNSW Sudden Cov | Streaming River HAT | +8.37 | +0.83 | 7/0/3 | 0.0183 | 0.02734 | 0.1225/0.1367 | 0.0288 | BH-FDR only |
| UNSW Sudden Cov | Adaptive XGBoost (Ours) | -3.09 | -0.86 | 1/0/9 | 0.0153 | 0.00391 | 0.1225/0.0273 | 0.0256 | Holm-11 |
| UNSW Sudden Cov | Adaptive LightGBM (Ours) | -2.94 | -0.78 | 1/0/9 | 0.0249 | 0.01367 | 0.1244/0.0820 | 0.0384 | BH-FDR only |
| UNSW Gradual Cov | Static DL-IID (INT8) | +16.08 | +1.07 | 10/0/0 | 0.0049 | 0.00195 | 0.0440/0.0215 | 0.0092 | Holm-11 |
| UNSW Gradual Cov | Static DL-IID + GA | +28.48 | +1.20 | 10/0/0 | 0.0025 | 0.00195 | 0.0248/0.0215 | 0.0056 | Holm-11 |
| UNSW Gradual Cov | Static XGBoost | +1.33 | +0.26 | 6/0/4 | 0.3914 | 0.55664 | 1.0000/1.0000 | 0.4851 | NS |
| UNSW Gradual Cov | Oracle ADWIN (DL-IID) | +1.86 | +1.93 | 10/0/0 | 8.97e-05 | 0.00195 | 0.0010/0.0215 | 0.0002 | Global Holm |
| UNSW Gradual Cov | Periodic K=4 (DL-IID) | +1.97 | +0.96 | 9/0/1 | 0.0088 | 0.00391 | 0.0706/0.0273 | 0.0155 | Holm-11 |
| UNSW Gradual Cov | Streaming River HAT | +7.03 | +0.84 | 8/0/2 | 0.0179 | 0.01953 | 0.1075/0.1172 | 0.0288 | BH-FDR only |
| UNSW Gradual Cov | Adaptive XGBoost (Ours) | -1.35 | -0.47 | 3/0/7 | 0.1362 | 0.19336 | 0.5447/0.7734 | 0.1816 | NS |
| UNSW Gradual Cov | Adaptive LightGBM (Ours) | -1.64 | -0.58 | 3/0/7 | 0.0767 | 0.06445 | 0.3833/0.3223 | 0.1054 | NS |
| UNSW Recurring | Static DL-IID (INT8) | +10.12 | +1.02 | 10/0/0 | 0.0064 | 0.00195 | 0.0514/0.0215 | 0.0115 | Holm-11 |
| UNSW Recurring | Static DL-IID + GA | +18.17 | +1.12 | 10/0/0 | 0.0038 | 0.00195 | 0.0375/0.0215 | 0.0075 | Holm-11 |
| UNSW Recurring | Static XGBoost | -0.84 | -0.22 | 4/0/6 | 0.4617 | 0.37500 | 1.0000/1.0000 | 0.5643 | NS |
| UNSW Recurring | Oracle ADWIN (DL-IID) | +0.32 | +1.09 | 9/0/1 | 0.0043 | 0.00977 | 0.0388/0.0684 | 0.0084 | Holm-11 |
| UNSW Recurring | Periodic K=4 (DL-IID) | +0.00 | +0.00 | 0/10/0 | 1.0000 | 1.00000 | 1.0000/1.0000 | 1.0000 | NS |
| UNSW Recurring | Streaming River HAT | +8.90 | +1.20 | 9/0/1 | 0.0024 | 0.00586 | 0.0267/0.0469 | 0.0056 | Holm-11 |
| UNSW Recurring | Adaptive XGBoost (Ours) | -1.42 | -0.63 | 2/0/8 | 0.0564 | 0.03711 | 0.3047/0.2227 | 0.0801 | NS |
| UNSW Recurring | Adaptive LightGBM (Ours) | -1.37 | -0.62 | 3/0/7 | 0.0621 | 0.04883 | 0.3047/0.2441 | 0.0868 | NS |
| UNSW Stationary | Static DL-IID (INT8) | +0.00 | +0.00 | 0/10/0 | 1.0000 | 1.00000 | 1.0000/1.0000 | 1.0000 | NS |
| UNSW Stationary | Static DL-IID + GA | +0.70 | +3.36 | 10/0/0 | 1.01e-06 | 0.00195 | 0.0000/0.0215 | 0.0000 | Global Holm |
| UNSW Stationary | Static XGBoost | -1.26 | -5.93 | 0/0/10 | 7.32e-09 | 0.00195 | 0.0000/0.0215 | 0.0000 | Global Holm |
| UNSW Stationary | Oracle ADWIN (DL-IID) | +0.00 | +0.00 | 0/10/0 | 1.0000 | 1.00000 | 1.0000/1.0000 | 1.0000 | NS |
| UNSW Stationary | Periodic K=4 (DL-IID) | +0.55 | +2.44 | 10/0/0 | 1.42e-05 | 0.00195 | 0.0001/0.0215 | 0.0000 | Global Holm |
| UNSW Stationary | Streaming River HAT | +1.40 | +2.54 | 10/0/0 | 1.04e-05 | 0.00195 | 0.0001/0.0215 | 0.0000 | Global Holm |
| UNSW Stationary | Adaptive XGBoost (Ours) | -1.26 | -5.93 | 0/0/10 | 7.32e-09 | 0.00195 | 0.0000/0.0215 | 0.0000 | Global Holm |
| UNSW Stationary | Adaptive LightGBM (Ours) | -1.30 | -5.31 | 0/0/10 | 1.91e-08 | 0.00195 | 0.0000/0.0215 | 0.0000 | Global Holm |
