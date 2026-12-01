# 原生 ETH/UCY 五折 Direct-K20 双教师消融

五折全部使用原生学习得到的 K20；各折 Full 按原开发规则选中。UNIV Full 为 S16，其他折为 S24。三个新折各新增 A-only、B-only 一次训练，ETH/ZARA1 复用已完成消融。

## 五折等权主表

| 学生 | JADE (m) | JFDE (m) | minADE (m) | minFDE (m) |
|---|---:|---:|---:|---:|
| A-only | 0.399856 ± 0.000652 | 0.748431 ± 0.000000 | 0.255400 ± 0.000474 | 0.406808 ± 0.000000 |
| B-only | 0.391553 ± 0.001375 | 0.740033 ± 0.000000 | 0.262347 ± 0.000772 | 0.436079 ± 0.000000 |
| Full | 0.395221 ± 0.000864 | 0.743882 ± 0.000000 | 0.258304 ± 0.000890 | 0.418895 ± 0.000000 |

先在每个推理种子内对五折等权平均，再对五个种子求均值和样本标准差（ddof=1）。每个种子独立 K20，标准差描述固定权重的推理波动。

## 配对差（Full−对照，cm）

| 比较 | JADE | JFDE | minADE | minFDE |
|---|---:|---:|---:|---:|
| Full - A-only | -0.4635 ± 0.1047 | -0.4549 ± 0.0000 | +0.2904 ± 0.0712 | +1.2087 ± 0.0000 |
| Full - B-only | +0.3668 ± 0.1219 | +0.3849 ± 0.0000 | -0.4043 ± 0.1091 | -1.7184 ± 0.0000 |

## 逐折结果与机制

- [ETH 报告](imported/eth/README.md)
- [HOTEL 报告](hotel/README.md)
- [UNIV 报告](univ/README.md)
- [ZARA1 报告](imported/zara1/README.md)
- [ZARA2 报告](zara2/README.md)

UNIV N_ge_9（907 窗），Full - A-only：ΔJFDE=-0.0978 cm，ΔL=+2.6179 cm，ΔG=-2.7157 cm。

UNIV N_ge_9（907 窗），Full - B-only：ΔJFDE=+2.4664 cm，ΔL=-2.3921 cm，ΔG=+4.8585 cm。

HOTEL N_2_8（301 窗），Full - A-only：ΔJFDE=-2.6588 cm，ΔL=-1.3823 cm，ΔG=-1.2765 cm。

HOTEL N_2_8（301 窗），Full - B-only：ΔJFDE=+2.9696 cm，ΔL=-1.6562 cm，ΔG=+4.6258 cm。

ZARA2 multi（921 窗），Full - A-only：ΔJFDE=-1.4830 cm，ΔL=+2.5832 cm，ΔG=-4.0662 cm。

ZARA2 multi（921 窗），Full - B-only：ΔJFDE=+0.8596 cm，ΔL=-0.0031 cm，ΔG=+0.8627 cm。

ZARA2 N_ge_9（214 窗），Full - A-only：ΔJFDE=-3.2854 cm，ΔL=+0.7329 cm，ΔG=-4.0183 cm。

ZARA2 N_ge_9（214 窗），Full - B-only：ΔJFDE=-1.0706 cm，ΔL=-0.7473 cm，ΔG=-0.3232 cm。

L/G 按窗等权；正式 minFDE 按人次加权，两者不可互换。各折完整人数分组、置乱检验与最大浮点差见逐折报告。空组不进入该组折均值，参与折数记录于 CSV。

## SDD 单列（px）

| 学生 | JADE | JFDE | minADE | minFDE |
|---|---:|---:|---:|---:|
| A-only | 9.6806 | 15.1698 | 8.3257 | 12.2648 |
| B-only | 9.5071 | 14.8995 | 8.3175 | 12.4473 |
| Full | 9.5210 | 14.7648 | 8.3196 | 12.3455 |

SDD 为独立像素协议，未并入 ETH/UCY 米制均值。其两位教师的作用见 imported/sdd/README.md。

## 归档与复现

固定配置及权重来源见各折 CONFIG.json/FROZEN.json，来源核验见 PRIOR_RESULTS.json、AGGREGATE_RECEIPT.json。运行 `bash direct_k20/fivefold_teacher_ablation/run.sh`。权重与原始轨迹留在训练主机；本轮到六个学生和五折汇总归档结束。
