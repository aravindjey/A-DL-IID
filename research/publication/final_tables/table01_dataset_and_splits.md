# Strictly Disjoint Five-Way Data Partitions and Stream Verification (100/100 Certificates Passing)

| Dataset Partition | Total Flows | Train | Val | Ref Cal | Replay Init | Stream Pool | Windows (Flows) | Overlaps / Dupes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| UNSW-NB15 (Full) | 175,341 | 105,204 (60%) | 17,534 (10%) | 8,767 (5%) | 8,767 (5%) | 35,069 (20%) + 82,332 official test | 18 x 1,500 (27,000) | 0 / 0 (PASS) |
| UNSW-NB15 (Known/Unseen) | 147,577 + 27,764 unseen | 88,545 (60%) | 14,758 (10%) | 7,379 (5%) | 7,379 (5%) | 29,516 known + 27,764 unseen | 18 x 1,200 (21,600) | 0 / 0 (PASS) |
| CICIDS2017 (Multi-Day) | 76,499 init + 85,501 future | 53,549 (70%) | 10,710 (14%) | 6,120 (8%) | 6,120 (8%) | Wed tail, Thu, Fri DDoS, Fri PortScan | 15 x 2,000 (30,000) | 0 / 0 (PASS) |
