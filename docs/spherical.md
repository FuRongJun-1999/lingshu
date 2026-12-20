# 全景方向对应与进程外比较

适用于完整 360° × 180° 的 2∶1 等距柱状投影（ERP）。普通透视照片请用[两帧跨视角核验](cross_view.md)。
宽高比只是格式检查，裁过的全景或拉宽的照片不满足几何前提。

```bash
python -m pip install -e ".[world]"
python -m bridges.recon_ext.panorama rings first.png second.png
```

命令在仓库根目录运行，图片须为 RGB。默认示例只使用 NumPy 和 Pillow。
`estimate.rotation` 将第二帧的单位射线旋转到第一帧坐标系，向量按列计算。
结果为 `candidate` 或带原因的 `deferred`。返回的 `observed=false`、
特征摘要和留出检查只供离线核验。相机平移、运动物体、重复景物和光照变化都可能破坏对应。
单靠方向一致不能证实身份或原地转头。不得据此增加观测次数、生成三角化基线或写入三维实体。

使用灵枢自己的蜂窝卷积和可训练投影，或需要逐目标核验时，见[跨视角学习与局部核验](hex_view.md)。

## 几何和评分

`lingshu.world.recon.spherical` 独立实现球面几何。参考
[360-JEPA 的方向约定](https://github.com/DeepCybo-PhysAI/360-JEPA/blob/51c0adcc81ea6d156041f3a9dce3aacd9a622bd0/pano_jepa/geometry.py)。
+X 朝前、+Y 向东、+Z 向北。从像素中心取射线，经度接缝左右环绕，纬度在顶底行截断。
各格立体角与中心纬度余弦成正比。给定旋转 R 时，`rotate_erp(a, R)` 在方向 u 的值取自 a 的 R·u。
该操作只改变表示，所有派生视角仍共用原始采集来源。

- `ring_features` 在 16×32 个方向分别取半径 3°、7°、15°、30° 的球面圆环。
  每个环取 24 点，按 RGB 计算均值和标准差。固定角半径可避免直接用矩形窗口时极区覆盖变窄。
- `correspondences` 只接收两份特征，按余弦相似度取近邻，零向量和并列最优暂缓。
  `estimate_turn` 将互为最近邻的对应按 2×2 格交错划分。用拟合部分做 128 轮三点采样与加权正交拟合。
  两部分各需至少 8 个误差不超过 12° 的内点，覆盖全场立体角至少 4%，占各自互匹配面积至少一半，
  并检查三个方向上的分布。阈值是筛选条件，输出未经概率校准。
- `score` 才使用外部旋转。方向误差按单向近邻评分，不用已经拟合出的旋转修正答案。
  `all_rays`、`seam`（距接缝 22.5° 以内）和 `polar`（纬度绝对值至少 60°）
  分开给出覆盖率、有效方向的加权中位误差、含缺测的 15° 内命中率。
  `mutual` 单列互配子集，`mutual_area` 给出它占全球的面积比例。
  命令行可追加 `--rotation` 和 9 个行优先数值，仅用于这项评分。

## 可选编码器

[原论文](https://arxiv.org/abs/2612.22573)的预训练编码器可作为对照。
这里只实现 W8 的全景特征接口。现有针孔相机 P2 不能直接表达全景，
因此不伪造 P1/P2 观测、P4 实体或景深。本接口不注册到默认引擎。
`bridges/` 与 `bench/` 均不进入 Python wheel。

1. 已在可信环境中得到形状为 16×32×1024 的特征时，可在**该环境**把 NumPy 数组用
   `grid.astype("<f4").tofile("a.f32")` 输出。每份恰好 2,097,152 字节，按行紧密排列。
   两份输入须来自同一编码器和预处理。主进程不读 pickle 或 PyTorch 存档。
2. 需要直接编码时，使用独立 Python 环境和经审阅的
   [上游源码及依赖版本](https://github.com/DeepCybo-PhysAI/360-JEPA/tree/51c0adcc81ea6d156041f3a9dce3aacd9a622bd0)。
   上游的 NumPy 版本约束与灵枢不同。先核对[权重说明](https://huggingface.co/Sofilyzia/360-JEPA)
   及 [DINOv3 许可](https://huggingface.co/Sofilyzia/360-JEPA/blob/main/LICENSE-DINOv3.md)。
   脚本不下载、不随包分发、不代为接受条款。
3. `--interpreter`、`--upstream` 和模型路径只能指向受信本地安装。解释器会执行代码，
   进程隔离用于分开依赖，并非运行任意外部程序的安全沙箱。上游模块与 C 版
   [固定发布文件](https://huggingface.co/Sofilyzia/360-JEPA/tree/755a68d38dca0afc7a520aa72f251acdae96471c)
   校验 SHA-256。未适配基线用本地 `model.safetensors` 与 `config.json`，需另行记录来源和版本。
   外部进程用标准输入输出传固定长度 RGB 和特征。缺依赖、版本不符、输出损坏或超时均报错，
   不改用其他特征。CPU 默认，显式 `--device cuda` 才使用 GPU。

```bash
python -m bridges.recon_ext.panorama grids a.f32 b.f32
python -m bridges.recon_ext.panorama encode a.png b.png --interpreter PYTHON --upstream REPO --checkpoint C_WEIGHTS
python -m bridges.recon_ext.panorama encode a.png b.png --interpreter PYTHON --upstream REPO --dino-dir DINO_DIR
```

## 留出场景基准

复用[实拍素材、分组和摘要](../bench/cross_view_scenes.csv)，准备步骤见[说明](cross_view.md#独立计分)。
基准另需 `.[video]`。给基准追加相同的外部环境和权重参数可在相同素材上对照。

```bash
python -m bench.bench_spherical DIR --split test --details
```

每个测试场景取原图及两次同光心转动，旋转为 Rz·Ry·Rx，角度分别为 (37°, −26°, 19°)
和 (151°, 58°, −33°)。先在原分辨率转动，再缩至 256×512。每份查询对照同一组 16 份原图，
按立体角加权均值向量做首位检索。另取其余 15 份中分数最高的一份作异源干扰。
每种方法单独选干扰图。这个检索只测同一资产的旋转副本，不能推断跨拍摄的同房间识别率。

本地无权重圆环基线在 16 个测试场景的 32 次旋转中，原图首位命中 32 次。
估计旋转时 29 次给出候选，全部在 5° 内，误差中位数 1.01°。另 3 次留出检查不通过。
32 对异源干扰均暂缓。逐方向的 15° 内平均命中率为 59.16%，极区 59.86%，接缝 57.44%。
各次加权中位误差再取中位数为 9.98°。本机单线程每批三图提取中位 34.6 ms，
一次检索和拟合中位 5.1 ms，不含文件读取、视图生成与计分。外部模式每批另含独立进程和模型启动。
这里只报告圆环基线，未用外部权重跑分。
