# p：数据集

本文件收录组件 p 预训练所用视频数据的要求、候选、下载状态与规模；训练方案见 [README](README.md)。

## 1. 要求、候选与下载

训练方案对数据的要求。

| 要求 | 来由 |
| --- | --- |
| 原生 60 fps，非插帧 | 一步预测按原生帧率进行。30 fps 的视频不当作 2 倍速的 60 fps 使用；它按 33.3 ms 的帧间隔使用，见 [README](README.md)「Predictor and Loss」的“帧间隔 Δt”一行 |
| 不含镜头切换的连续片段，一两秒即可 | 状态沿时间传递，镜头切换会打断状态；记忆不超过约 10 帧，片段不必长 |
| 只用真实视频 | 由静态图像经仿射变换合成的伪视频带有重采样的痕迹，运动也只有平面一种，不用 |
| 片段数量多、场景多样 | SVReg 的标准差按位置跨片段估计 |
| 相机自身在运动 | 自身运动要由图像推出，静止机位学不到 |

每帧像素位移的分布不必与部署一致。卷积骨干对位移大小没有硬性的工作点，小位移在第一层比较，大位移在感受野更大的深层比较；训练数据的位移范围盖住部署时的范围即可，随机缩放裁剪本身就把这个分布拉得很宽。

公开候选。 以下均为原生 60 fps 或接近 60 fps，数字读自原文或数据集页面。

| 数据集 | 规模 | 帧率与分辨率 | 视角与内容 | 获取与许可 |
| --- | --- | --- | --- | --- |
| Walking Tours [1] | 10 段，每段 59 分钟至 2 小时 55 分，合计约 16 小时 | 60 fps，3840×2160 | 手持步行，城市街道，另有一段野生动物园 | YouTube 链接加下载脚本，CC-BY 4.0 |
| WT++ [2] | 58 段，94.5 小时，含 Walking Tours 的 10 段 | 60 fps | 城市步行 | [视频编号清单加下载脚本](https://huggingface.co/datasets/FunAILab/WalkingToursPP)，CC-BY 4.0 |
| EPIC-KITCHENS-55 [3] | 55 小时 | 59.94 fps，1920×1080 | 头戴 GoPro，厨房内近距离操作 | 直接下载，CC BY-NC 4.0 |
| EgoLive [4] | 1680 小时，65866 段，每段 1 至 3 分钟 | 60 fps，双目各 2160×2160，另有 200 Hz 的 IMU | 头戴设备，家务、零售等操作任务 | 经京东云的数据市场获取；论文自称开源，数据集的许可条款没有写明 |
| DL3DV-10K [5] | 10510 个场景 | 4K，60 fps 或 30 fps 两种 | 绕静态场景拍摄 | 需申请，自有的使用条款 |

查过而不满足帧率的有 Ego4D、Sekai 的发布版与 EgoPet 的发布版，均为 30 fps。后两者的原始视频来自 YouTube 与 TikTok，Sekai 的原片为 30 至 60 fps，重新下载并按帧率筛选是一条扩充途径。GrandTour 是四足机器人数据，只有 5 小时出头，相机为 10 至 30 fps。Ego-Exo4D 外部 GoPro 的帧率未查到。EPIC-KITCHENS-100 新增的 45 小时为 50 fps。低机位的足式平台与动物视角的数据集（GrandTour、SCAND、EgoPet、DECADE、Wild-Places）查到的均在 30 fps 以下，这一视角的原生 60 fps 数据只能自采。

取舍与下载状态（2026-12-11）。 数据存放于 `D:\datasets`，下载合计限速 4 MB/s。

| 数据集 | 取舍 | 帧率 | 体积 | 状态 | 卡点 |
| --- | --- | --- | --- | --- | --- |
| EPIC-KITCHENS-100 | 要 | 59.94 fps 423 段（52.5 h），50 fps 268 段（45.7 h），另有 9 段为 29.97、47.95、90 fps | 约 1.24 TB | 子集下载中：170 段，5.6 h，约 67 GB | 无 |
| Walking Tours 与 WT++ | 要 | 60 fps | 58 段，约 95 h，1080p60 约 240 GB | 子集下载中：每段取连续的 5 分钟，合计 4.8 h，约 12 GB | 无 |
| DL3DV-10K | 要 | 60 与 30 fps 混合 | 视频版 6.9 TB，960P 版 5.7 TB | 排在 Egocentric-10K 之后：视频版 10203 个场景中随机取 345 GB | 960P 版每个场景只有约 330 幅稀疏抽取的图像，不能用；视频版 `DL3DV/DL3DV-ALL-video` 的条款须单独同意。抽查 6 段均为 3840×2160，其中 4 段 60 fps、2 段 30 fps，时长 1 至 2 分钟 |
| Egocentric-10K | 要 | 30 fps | 16.4 TB，2144 名工人 | 排在 GrandTour 之后：700 GB，按工人均匀取 | 无 |
| Egocentric-100K | 要 | 30 fps | 25.5 TB，456×256 | 排在 LAVIB 之后：120 GB，按工人均匀取 | 分辨率低于 768 的输入 |
| EgoLive | 不要 | 60 fps | 1680 h，体积未知 | 不下 | 未找到可下载的数据集 |
| GrandTour | 要 | HDR 相机标称 30 fps，发布的话题另有 10 Hz 的记载，两者未核对 | 2.68 TB | 排在 EPIC-KITCHENS 之后：全部任务的三路 HDR 相机图像，约 160 GB | 无 |
| DECADE | 不要 | 发布为 5 fps | 380 段 | 不下 | 未找到可下载的数据集 |
| X4K1000FPS | 不要 | 1000 fps | 4408 段，每段 65 帧，合计不到 5 分钟 | 不下 | 未找到可下载的数据集 |
| LAVIB | 要 | 60 fps | 222 GB，一个 gzip 压缩的 tar 分成 11 卷 | 排在 Walking Tours 之后：第一卷，20 GB，约 9% | 无 |

帧率低于 60 fps 不构成卡点，这类数据按各自的帧间隔使用，见 [README](README.md)「Predictor and Loss」的“帧间隔 Δt”一行。

下载脚本在本目录，各自一条命令，可断点续跑，逐个文件校验：

```powershell
powershell -NoProfile -File download_epic_kitchens.ps1
powershell -NoProfile -File download_walking_tours.ps1
powershell -NoProfile -File download_grand_tour.ps1
powershell -NoProfile -File download_lavib.ps1
powershell -NoProfile -File download_dl3dv.ps1
powershell -NoProfile -File download_egocentric.ps1 -Repo builddotai/Egocentric-10K  -Root D:\datasets\egocentric_10k  -BudgetGB 700
powershell -NoProfile -File download_egocentric.ps1 -Repo builddotai/Egocentric-100K -Root D:\datasets\egocentric_100k -BudgetGB 120
```

各数据集按同一比例取样，约为各自体积的 5%；Egocentric-10K 与 Egocentric-100K 合用 820 GB。两家均需先在数据集页面同意条款，并设置 `HF_TOKEN`。EPIC-KITCHENS 的子集按参与者取：每位参与者从最短的录像取起，59.94 fps 部分取够 230 秒，50 fps 部分取够 280 秒。按体积等比例时，30 fps 的 Egocentric-10K 占合计的 66%。

规模的参照。 V-JEPA 2 [6] 的预训练数据 VideoMix22M 未作为数据集发布，论文只列出来源（其表 1）：

| 来源 | 样本数 | 时长 | 采样权重 | 获取 | 帧率 |
| --- | --- | --- | --- | --- | --- |
| Something-Something v2 | 16.8 万 | 168 小时 | 0.056 | 直接下载 | 12 fps |
| Kinetics | 73.3 万 | 614 小时 | 0.188 | 官方镜像直接下载 | 上传者的原始帧率，不统一 |
| HowTo100M | 110 万 | 13.4 万小时 | 0.318 | 视频编号，自行抓取 | 未说明 |
| YT-Temporal-1B | 1900 万 | 160 万小时 | 0.188 | 视频编号，自行抓取 | 未说明 |
| ImageNet | 100 万幅 | — | 0.250 | 直接下载 | — |

它按 4 fps 采样，对源的帧率没有要求；我们要相邻 16.7 ms 的两帧，这套数据不能直接使用。它的筛选办法可以借用：对视频编号清单切分镜头，取中间帧的图像特征聚类，再按与目标数据的相似度检索；YouTube 的下载可指定 60 fps 的流，Walking Tours、WT++ 与 Sekai 的原片即如此得到。

公开数据与机体的差距。

| 项目 | 公开数据 | 机体 |
| --- | --- | --- |
| 相机高度 | 约 1.6 m | 约 0.2 m |
| 运动形态 | 人的步态，或手持稳定器 | 四足步态，俯仰与滚转的频率高 |
| 传感器 | 手机或 GoPro，经机内处理与强压缩 | IMX577，卷帘快门，自己的 ISP |

分阶段的用法。

| 阶段 | 数据 | 用途 |
| --- | --- | --- |
| 方法调通 | Walking Tours 与 WT++，补 EPIC-KITCHENS 的室内近景 | 原生 60 fps，自身运动持续，无镜头切换 |
| 扩大规模 | EgoLive，若许可允许 | 规模最大，且自带双目与 IMU |
| 最终训练 | 自采：在机体高度上拍摄 | 视角、传感器与部署一致 |

自采不必等机体造好，把相机固定在约 0.2 m 高的载体上即可；组件 k 在定制板到货前使用的 USB 3 Bayer 相机也可先用。论文最大的任务只用了 47 万帧，即 60 fps 下约 2 小时。

抖动由增强合成。 素材是否带防抖不构成约束，训练时对画面施加随机 affine 变换即可。增强的时间结构决定骨干学到什么：

| 增强的时间结构 | 对目标而言 | 骨干学到的 |
| --- | --- | --- |
| 逐帧独立的随机 affine | 无法由状态预测，与噪声同等对待 | 对这种抖动不敏感，相当于学出防抖 |
| 时间上平滑的随机 affine 轨迹，带惯性 | 可由状态预测 | 把它当作自身运动编码进去 |

两者可以叠加。同一个输入里的两帧要取轨迹上相邻的两个采样，各自施加自己的变换，不能共用一个；否则 6 通道输入内部看不到这次抖动。

## 2. 下载子集的规模

按上面的下载子集换算：

| 数据集 | 时长 | 帧率 | 帧数 |
| --- | --- | --- | --- |
| EPIC-KITCHENS-100 | 5.6 h | 59.94 与 50 fps | 约 110 万 |
| Walking Tours 与 WT++ | 4.8 h | 60 fps | 约 104 万 |
| LAVIB | 约 7 h | 60 fps | 约 150 万 |
| GrandTour，三路相机 | 约 15 相机小时 | 10 或 30 fps，未核对 | 约 54 万至 162 万 |
| DL3DV-10K | 约 13 h | 60 与 30 fps | 约 260 万 |
| Egocentric-10K | 约 427 h | 30 fps | 约 4600 万 |
| Egocentric-100K | 约 475 h | 30 fps | 约 5100 万 |
| 合计 | 约 950 h | | 约 1.04 亿 |

一个 epoch 的网格 token 数：除 Egocentric-100K 外按 768×768 每帧 2304 个，约 122 B；Egocentric-100K 按原生的 456×256 每帧约 448 个，约 23 B；合计约 145 B。全部按 384×384 时，前者为约 31 B。原生 50 至 60 fps 的数据约 27 小时、约 550 万帧，占帧数的 5%；两个 Egocentric 数据集占 93%。

## 参考

1. Venkataramanan 等. [Is ImageNet worth 1 video? Learning strong image encoders from 1 long unlabelled video](https://arxiv.org/abs/2310.08584)，ICLR 2024；[Walking Tours 数据集](https://huggingface.co/datasets/shawshankvkt/Walking_Tours)。
2. [I Have a Stream: Making Self-Supervised Learning Work on Continuous Video](https://arxiv.org/abs/2609.40333)，arXiv 2609.40333，2026。
3. Damen 等. [Scaling Egocentric Vision: The EPIC-KITCHENS Dataset](https://arxiv.org/abs/1804.02748)，ECCV 2018。
4. [EgoLive](https://arxiv.org/abs/2604.23570)，arXiv 2604.23570，2026。
5. Ling 等. [DL3DV-10K: A Large-Scale Scene Dataset for Deep Learning-based 3D Vision](https://arxiv.org/abs/2312.16256)，CVPR 2024。
6. Assran 等. [V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning](https://arxiv.org/abs/2506.09985)，arXiv 2506.09985，2025。
