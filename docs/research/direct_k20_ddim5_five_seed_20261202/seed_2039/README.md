# Direct-K20：DDIM 步数、参数量与推理时延

固定六个数据集原生 Full 的开发集入选权重，测试 seed=2035，K=20；仅改变 DDIM 步数。训练更新为 0。
本轮经用户指定使用测试集作冻结推理对照，不据此重选权重或报告最佳步数。

状态：实验运行中，性能结果待全量预测封存后统一评分。

## 参数与计时口径

参数量包含线上学生、Provider 观测编码器、Flow、候选修正头、桥观测编码器和去噪器；不计旧配对头和教师依赖网络。另列 B 的线上参数。参数按对象去重，学生训练可更新部分单列。
计时使用同一 RTX 5070 Ti、FP32、单窗 K20，输入已在 GPU。包含两路编码、噪声构造及完整桥；不含读盘、模型加载或输入搬运。按人数分层固定选窗，预热两次、重复五次，逐次同步 CUDA。分层样本总体不是测试集自然人数权重。显存峰值包含加载器驻留的未调用教师模块。

## 交付文件

- CONFIG.json：事前配置；各折 IDENTITY.json：权重与成员身份。
- PARAMETERS.csv、LATENCY_RAW.csv、LATENCY_SUMMARY.csv：参数及同设备计时。
- SUMMARY.csv、PER_WINDOW.csv：四项指标及相对 20 步的配对差。
- BASELINE_REPLAY.csv、SCORE_RECEIPT.json：历史回放和评分收据。
- RUNNING.json、HARDWARE.json：命令和硬件信息。

复现命令：bash direct_k20/ddim_efficiency/run.sh

