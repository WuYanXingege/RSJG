# ZARA1 Direct-K20 双教师消融

S24 已封存轨迹在 602 个多人测试窗保留原始配对时，JADE 为 0.301404 m，JFDE 为 0.598709 m。为每个人独立置乱槽位后，二者分别为 0.323458 m 和 0.654431 m，增加 2.205 cm 和 5.572 cm。逐人 minADE、minFDE 的最大绝对差均为零。全窗共享同一置换时，四项指标均逐窗相同。

| 学生 | 全体 JADE（m） | JFDE（m） | minADE（m） | minFDE（m） |
|---|---:|---:|---:|---:|
| A-only | 待训练及冻结测试 | — | — | — |
| B-only | 待训练及冻结测试 | — | — | — |
| Full，S24 | 0.283438 | 0.554962 | 0.193567 | 0.306255 |

Full 行复现自 ZARA1 原归档的全部 705 窗、5 个推理种子。置乱对每个窗口、每个种子独立做 32 次，每次评分使用 20 个完整场景。训练教师的边际作用需要两个单教师学生分别训练及选模后才能测量。

CONFIG.json 固定蒸馏项和训练配方。ASSET_CHECK.json 记录 2,889 个训练窗口的教师缓存和冻结模型身份。RETENTION_CHECK.json 记录 24 个完整轮次断点与原选择器的恢复核验。SHUFFLE.csv、SHUFFLE_PER_SEED.csv 和 SHUFFLE_RECEIPT.json 给出实测结果。复现命令为 bash direct_k20/teacher_ablation/run.sh。
