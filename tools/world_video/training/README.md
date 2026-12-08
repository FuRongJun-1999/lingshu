# 原生框选的训练与导出

`--mode native` 在首帧接收人工框。图像、视频时序和宽高比三路观察器各自估计后续位置，用空间重合程度融合候选框。三路由同一个从随机参数训练的七邻域错行卷积编码器发展而来。每路的模板图计算首帧局部特征，搜索图给出中心响应、位置偏移、尺寸及前景分数。训练使用 PyTorch 2.12.1 和 CUDA，导出使用 ONNX 1.23.2、opset 17。v3 沿用六张自训图，在 CPU 上通过 ONNX Runtime 执行。已有 OpenCV DNN 环境也可运行，检查点记录新会话选用的引擎。ViTTrack 与 NanoTrack V3 仅参与独立评测。

## 训练数据

- COCO 2017 `val2017` 在此实验中作为开发语料。按标注筛出 4,911 张图中的 12,121 个实例，使用原图 ID 对 13 取余分开训练与内部验证。[COCO 数据](https://cocodataset.org/#download)
- DAVIS 2017 官方训练列表共 60 段。与评测视频进行画面近重复筛查后保留 52 段，共 7,764 个裁剪。`overlap.json` 记录纳入及排除项。[DAVIS 数据](https://davischallenge.org/davis2017/code.html)
- YouTube-VOS 2018 训练包包含 3,471 段。固定种子抽取 1,700 段，近重复筛查保留 1,573 段，其中 1,572 段产生合格裁剪。1,479 段的 32,872 个裁剪用于训练，93 段的 1,980 个裁剪用于内部验证。筛查用到评测画面的缩略图，阈值筛查可能漏掉重新剪辑的视频。评测视频和标注均不进入梯度更新。[数据说明](https://youtube-vos.org/dataset/vos/) · [使用的训练包镜像](https://huggingface.co/datasets/JiaHuang01/Youtubevos_train/tree/7855adf7e2e8e9386b578f58d490f25c1886368d)

## 复现

在独立训练环境中安装支持 CUDA 的 PyTorch，以及 NumPy、Pillow、opencv-python-headless、onnx。在本目录运行下列命令。`vot18`、`vot19`、`vot21` 分别指向 60、12、4 段评测 AVI 所在目录。YouTube-VOS ZIP 的根目录包含 `Annotations/` 和 `JPEGImages/`，本次使用的文件 SHA-256 为 `7c6c59425208e10e5cd3d81a23008e4be042f40db4d62c8b02f74d17a6d88f2d`。

```sh
python prepare_pairs.py val2017.zip annotations_trainval2017.zip coco
python prepare_video_pairs.py DAVIS-2017-trainval-480p.zip davis vot18 vot19 vot21
python prepare_youtube.py Youtube_vos_train.zip davis/eval.npz youtube --sequences 1700
python train_hex.py coco static --steps 7200 --batch 48
python export_observer.py static/native --weights static/step-7200.pth
python train_hex.py coco motion --video-data davis --initial static/step-7200.pth --steps 4800 --batch 48
python export_observer.py motion/native --weights motion/step-4800.pth
python train_spatial.py coco spatial --video-data davis --initial static/step-7200.pth --steps 4500 --batch 32
python train_trajectories.py youtube shape --initial spatial/step-4500.pth --steps 9500 --stop-after 3200 --batch 32
python train_trajectories.py youtube shape --initial shape/step-3200.pth --offset 3200 --steps 6300 --batch 24 --lr 0.00065
```

宽高比观察器的第二阶段从第 3,200 步的有效检查点重建优化器。第一阶段训练使用 cuDNN 自动选核，不同 GPU 或库版本的再次训练可产生不同权重。`static`、`motion`、`shape` 的模板和搜索图分别对应随包的 `native-*`、`native-motion-*`、`native-shape-*`。发布实验所用检查点的 SHA-256 为 `c17d0d946b233ae436dd59aa9c57b914001ce2c9ce5099a2f2779c4d46d18ef2`（图像）、`e4d15ad13542a0146906207733782cab70dab4b5fdb9d99143c2b484dfcf6f40`（时序）、`0ce9486e3a03d3fecf6f01284f49ef43b0bd6db25560cc132b2f389a6de4e8a5`（宽高比）。

## v12 `HexTrackV2`（`--mode native-verified`）

`--mode native-verified` 在启用 ONNX Runtime CPU 时使用单一自研骨干与双模板注意力头 `HexTrackV2`（模型版本 `hex-region-12-e1ab8dcf-ae736e44`，`0.63M` 参数，拆分 ONNX 共 `2.63 MB`：`native-v2-backbone.onnx` + `native-v2-head.onnx`）。骨干沿用灵枢七邻域错行六边形卷积 `DWHexConv`（导出折叠核）与多尺度倒残差结构，头部结合首帧锚点与动态近帧双模板交叉注意力、空间降采样自注意力、前景/背景余弦对比通道及无锚框 `(l, t, r, b)` + 在场判别 + 掩码分支；未安装 `onnxruntime` 时自动回退至 `v11` OpenCV 三分支路径，且 `v1..v11` 历史检查点保持逐位兼容。

### v12 零泄漏训练数据（共 244,079 张 `224×224` 各向同性 RGBA 裁剪）

所有视频语料均按全部 129 段评测视频（VOT2018 60、VOT2019 12、VOT2021 4、DAVIS-val 30、VOT-LT2019 23，共 9,436 条画面缩略图签名及其水平镜像）执行严格近重复与序列名筛查，评测视频和标注不进入梯度更新：

- **YouTube-VOS 2018 完整训练集**：筛查全部 3,471 段，排除 386 段，保留 **3,085 段**，提取 **102,086** 张掩码裁剪（5,368 条训练轨迹 / 298 条内部验证轨迹）。
- **DAVIS 2017 官方训练集**：筛查全部 60 段，排除 13 段，保留 **47 段**，提取 **7,214** 张掩码裁剪（105 条训练轨迹 / 4 条内部验证轨迹）。
- **COCO 2017 `val2017` + `train2017`**：保留多边形实例掩码与类别 ID（用于 55% 同类难负样本干扰物合成），分别提取 **14,779** 张与 **120,000** 张裁剪。

### v12 复现与权重摘要

训练在 RTX 4060 Laptop GPU（PyTorch 2.11.0+cu128，ONNX 1.23.2 opset 17）上从随机初始化共训练 45,000 步（`batch=32`、余弦学习率 `1.2e-3`、前段 BF16 / 后段 FP32+TF32、EMA 权重），最后对 `ckpt-35000 / 40000 / 45000` 按 `0.25 / 0.35 / 0.40` 做 SWA Model Soup 权重平均并刷新 BatchNorm 统计量后导出随包 ONNX：

```sh
python prepare_hexv2_corpora.py eval-index --out eval_all129.npz <eval_video_dirs...>
python prepare_hexv2_corpora.py davis --archive DAVIS-2017-trainval-480p.zip --eval-index eval_all129.npz --out corpora/data_davis_224
python prepare_hexv2_corpora.py youtube --archive Youtube_vos_train.zip --eval-index eval_all129.npz --out corpora/data_ytvos_full_224
python prepare_hexv2_corpora.py coco --split val2017 --images-zip val2017.zip --annotations-zip annotations_trainval2017.zip --out corpora/data_coco_val_224 --max-per-image 4
python prepare_hexv2_corpora.py coco --split train2017 --images-zip train2017.zip --annotations-zip annotations_trainval2017.zip --out corpora/data_coco_train_224 --max-per-image 3 --max-total 120000
python train_hexv2.py --corpora corpora --out run_v2 --steps 45000 --batch 32 --lr 1.2e-3 --video-ratio 0.50 --save-every 5000
python train_hexv2.py --corpora corpora --out onnx_soup --soup run_v2/ckpt-35000.pth run_v2/ckpt-40000.pth run_v2/ckpt-45000.pth --soup-weights 0.25 0.35 0.40
```

随包权重 SHA-256：
- `lingshu/world_video/assets/native-v2-backbone.onnx`（`1,353,203` 字节）：`e1ab8dcf5a21aa1f8732217199ca3574424e70ade35cee0785e87c8613787be0`
- `lingshu/world_video/assets/native-v2-head.onnx`（`1,276,385` 字节）：`ae736e4495a32c3850f0504a45da9e99fb1a456bd07f156733d2b25dd8c3c305`
