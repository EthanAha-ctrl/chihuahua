# p：model

本组件的对象是image embedding backbone。
骨干为魔改的 `regnetx_1.6gf`.
去掉分类头，输入为 6 通道（当前帧与 1 帧历史按通道拼接），stage 4 的步长改为 1，其后接 912 → 1280 的 1×1 卷积.
输入有两个 view，共用一套权重：768×768×6 输出 48×48 的网格，384×384×6 输出 24×24 的网格.
每个格子的 1280 维对半切开，前 640 维为增量 g，后 640 维为门的 logit a；潜变量 z 由主机递推得到，每个 token 为 640 维，见 [README](README.md)「总览」.
整个骨干留在两块 Hailo-8 上。
结构见下图，由 `draw_network.py --input-side 768 --project 1280 --gated` 自 `float_regnet.py` 的前向形状生成.
图中画的是 768×768×6 的 view。以下事项按顺序排列。

![regnetx_1.6gf encoder](../../../docs/p_regnetx_encoder.png)

1. 评估魔改骨干在 Hailo-8 上的性能与 context 数。 判据为每拍 16.7 ms 内两块卡各完成 2 幅，即每卡每秒 120 幅。

| 步骤  | 内容                                                                | 产出                             |
| --- | ----------------------------------------------------------------- | ------------------------------ |
| 1   | 在 PyTorch 中魔改 `regnetx_1.6gf`：去分类头，输入 6 通道，stage 4 步长改为 1，导出 ONNX | ONNX                           |
| 2   | 用组件 f 的脚本经 DFC 编译                                                 | context 数、HEF 中的估计 FPS         |
| 3   | 在两块 Hailo-8 上实测                                                   | 每卡每拍 2 幅时的吞吐与单帧时延，含 PCIe 往返    |


步骤 1 至 3 的结果如下，编译均带 `--performance`：

| 模型                               | 输入        | 输出         | 权重            | context 数 | 编译耗时  | FPS | Latency  | 功耗    |
| -------------------------------- | --------- | ---------- | ------------- | --------- | ----- | --- | -------- | ----- |
| 魔改 `regnetx_1.6gf`               | 384×384×6 | 24×24×912  | Model Zoo     | 1         | 8 min | 949 | 3.21 ms  | 4.x W |
| 魔改 `regnetx_1.6gf`，加 912→1280 的头 | 768×768×6 | 48×48×1280 | Model Zoo，头随机 | 1         | 4 h   | 208 | 10.14 ms | 4.x W |
| 魔改 `regnetx_1.6gf`               | 384×384×6 | 24×24×1280 | Model Zoo，头随机 | 1         | ?     | ?   | ?        | ?     |

模型的参数量为 9.42 M. 含 PCIe 往返的单拍时延、以真实相邻帧校准，以及步骤 4。复现命令如下，在 DFC 主机上运行，产物位于 `artifacts/p/encoder_<label>/`：

```bash
./download.sh --with-hailo-regnetx-1.6gf --with-imagenette
src/components/p_regnetx_integer_replica/trial_encoder.sh regnet_zoo_6ch --in-channels 6 \
    --pretrained artifacts/p/regnetx_1.6gf.onnx
src/components/p_regnetx_integer_replica/trial_encoder.sh regnet
src/components/p_regnetx_integer_replica/trial_encoder.sh regnet_zoo_6ch_512 --input-side 512 --in-channels 6 \
    --pretrained artifacts/p/regnetx_1.6gf.onnx
src/components/p_regnetx_integer_replica/trial_encoder.sh regnet_zoo_6ch_768 --input-side 768 --in-channels 6 \
    --pretrained artifacts/p/regnetx_1.6gf.onnx
src/components/p_regnetx_integer_replica/trial_encoder.sh regnet_zoo_6ch_768_proj640 --input-side 768 --in-channels 6 \
    --project 640 --pretrained artifacts/p/regnetx_1.6gf.onnx
src/components/p_regnetx_integer_replica/trial_encoder.sh regnet_zoo_6ch_768_proj1280 --input-side 768 --in-channels 6 \
    --project 1280 --pretrained artifacts/p/regnetx_1.6gf.onnx
hailortcli benchmark artifacts/p/encoder_regnet_zoo_6ch/encoder.hef -t 15 --batch-size 1
```

## 卷积之后是否在 HTP 上加 attention


卷积骨干的有效感受野小于全图，缺的是全局上下文；因果掩码下，这个缺口对排在序列前部的图像 token 补不上。纯卷积特征直接进语言模型有先例（Frozen、ConvLLaVA；Fuyu 不设视觉编码器）.
骨干落在哪一行目前是假设。按 [README](README.md) 中关于弱预测器的论述，弱预测器只留下缓变量及其变化率，静止的纹理、文字与物体外观属于缓变量，目标既不要求丢掉也不要求保留；潜变量取窄头时容量还会进一步限制它。实际留下多少就不知道了。

消融。 联合训练时比较 0、2、4 个双向视觉块三种配置，语言模型保持不变，使比较的是视觉块本身的贡献。
