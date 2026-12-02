# SDD 无蒸馏与无轨迹监督消融

本次新增两个学生训练；尚无新变体的开发或测试成绩。Full 复用原生 S24 权重及封存预测。

| 变体 | 逐人教师 TA | 整场教师 TB | 端点真值监督 | 轨迹训练监督 |
|---|---:|---:|---|---|
| No-distillation | 0 | 0 | 保留 | 第 13–24 轮保留 |
| No-trajectory | 原系数 | 原系数 | 保留 | 全部 24 轮关闭 |
| Full（复用） | 原系数 | 原系数 | 保留 | 第 13–24 轮启用 |

两个新学生分别从与 Full 相同的随机初始状态训练，不从 S24 微调。每项仅关闭指定损失，保持其余项系数及窗/人次归一化。无轨迹监督仍消费原抽窗随机流，测试仍运行完整 20 步 DDIM。预检查的真实轨迹反传不执行优化器更新，单独记录调用次数。

固定 27 个拟合视频（5,162 窗）、3 个开发视频 gates_1、gates_6、bookstore_2（558 窗），seed=3201，FP32，AdamW，lr=3e-4，weight decay=1e-4，逻辑批 16 窗，梯度裁剪 5，24 轮，K=20。冻结编码器、Flow、候选修正头和扩散桥。第 12/16/20/24 轮以 seed=2035 评估完整开发集，按相对 B 四项像素误差比值的最大值、均值、轮次依次排序。

两项学生均冻结后，使用 2035–2039 分别生成 K20 测试预测；全部新增预测封存后统一评分。Full 的 9,995 份预测复用，镜像 validation/test 只计一次。四项指标以原视频像素计：联合项按窗等权，边缘项按人次加权。

两个训练可同卡并行，各设 27% PyTorch 显存上限。现有 DDIM 任务继续运行。内存紧张时本实验保存完整更新后让出；辅助任务 OOM 时从原断点串行恢复。每项有独立锁、日志、优化器和 RNG 状态。

保留所有 24 个完整轮次的可恢复 checkpoint，以及 best/selected/final/last。TOP5.json 仅按原开发选模指标排序；原协议只评四轮，因此最终只有四个可排名的轮次，不新增评估或虚构第五个得分，其余完整权重均保留。

启动前核验见 [CPU_CHECKS.json](CPU_CHECKS.json)，固定配方见 [CONFIG.json](CONFIG.json)，源码哈希见 [CODE_IDENTITY.json](CODE_IDENTITY.json)。

```bash
bash direct_k20/sdd/objective_ablation/run.sh
```

运行输出：`RSJG_EBJD_assets/experiments/sdd_objective_ablation_20261202/`。
训练日志：`No-distillation_train.log`、`No-trajectory_train.log`；控制器状态：`CONTROLLER.json`；每项进度和恢复权重分别写入对应子目录。

本次不新增 ETH/UCY 训练，不根据测试结果修改配方或选轮。
