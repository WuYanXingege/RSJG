# ETH/UCY 五折训练目标消融（运行中）

本轮在 ETH、HOTEL、UNIV、ZARA1、ZARA2 各训练一次 No-distillation 和 No-trajectory，复用原生 Full。共十个新学生，固定 seed=3201、24 轮、逻辑批16、FP32、K20。开发集仅在12/16/20/24轮评估，以原B四项归一化误差的最大值、均值、较早轮次选模。

No-distillation 只将 TA/TB 系数置零，保留真值终点与后半程轨迹监督。No-trajectory 保留双教师和终点监督，将训练轨迹损失置零，仍推进原轨迹抽样随机流。所有变体的开发与测试均使用20步DDIM。测试2035–2039各自独立K20，冻结同折两份学生后封存预测，再统一评分该折。五折在相同seed内等权平均后，再计算五seed均值和样本标准差。原生 Full 不重新训练，不引入19+1或人数路由。

当前为启动归档，尚无本轮真实成绩。完整报告将由后台控制器在评分完成后写入各折目录与本目录，并自动推送同一分支。

## 资源与恢复

一张RTX5070Ti，初始两个并行GPU worker，各40% PyTorch显存上限，启动门槛6500MiB空闲；低于1800MiB或出现外部GPU任务时仅让出本实验worker。OOM自动降低至单worker并从原断点恢复。保留每个完整epoch以及best/selected/final/last；TOP5文件只含4个官方开发评估轮的真实排名，不虚构第五个分数。

## 运行命令

```bash
bash direct_k20/objective_ablation/run.sh
```

该命令带独占控制器锁，断点与每个worker日志位于训练主机的 `RSJG_EBJD_assets/experiments/ethucy_objective_ablation_20261202/`。`CONTROLLER.json` 显示实时阶段，`<fold>/train_<variant>.log` 为训练日志。初步预计整个队列约18–26小时，实际以训练和轨迹反传阶段的吞吐更新。
