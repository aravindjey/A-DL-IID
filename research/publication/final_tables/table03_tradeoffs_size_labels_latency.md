# Model Size, Label Budget, Stationary Stability, and Detection Performance Trade-Offs (10 Seeds)

| Model | Size (KB) | Mean Non-Stat F1 (%) | Mean Natural F1 (%) | Stationary F1 (%) | Mean Drift Labels | Stationary Adapts | Mean Adapt Time (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A-DL-IID (Ours, INT8) | 132.7--150.7 | 85.77 | 72.76 | 93.71 | 759 | 0.0 | 1.16 |
| Adaptive XGBoost (Ours) | 170.8--250.8 | 88.08 | 78.03 | 94.97 | 926 | 0.0 | 1.18 |
| Adaptive LightGBM (Ours) | 379.3--408.4 | 88.25 | 78.56 | 95.00 | 973 | 0.0 | 1.89 |
| Oracle ADWIN (DL-IID) | 132.7--150.7 | 84.91 | 72.17 | 93.71 | 484 | 0.0 | 0.44 |
| Periodic K=4 (DL-IID) | 132.7--150.7 | 84.78 | 72.66 | 93.16 | 1157 | 4.0 | 1.08 |
| Streaming River HAT | 5485.9--9105.8 | 79.95 | 69.88 | 92.31 | 2636 | 18.0 | 1.26 |
| Static RandomForest | 2807.5--19221.1 | 84.17 | 67.20 | 94.94 | 0 | 0.0 | 0.00 |
| Static XGBoost | 260.6--437.4 | 82.44 | 66.27 | 94.97 | 0 | 0.0 | 0.00 |
| Static LightGBM | 515.9--525.8 | 81.66 | 64.45 | 95.00 | 0 | 0.0 | 0.00 |
| Static MLP | 56.5--74.5 | 77.90 | 66.67 | 93.73 | 0 | 0.0 | 0.00 |
| Static DL-IID (INT8) | 132.7--150.7 | 76.92 | 66.58 | 93.71 | 0 | 0.0 | 0.00 |
| Static DL-IID + GA | 115.7--126.7 | 70.35 | 63.28 | 93.01 | 0 | 0.0 | 0.00 |
