# 双目点对的复核次序

复核预算有限时，可以请求灵枢先列出局部外观对水平位移较敏感、校正后亮度残差较小的点对。

```bash
python -m lingshu.world.recon.cross_view left.png right.png --rectified 192 --pairs --ranked
```

Python 入口为 `match_rectified(left, right, max_disparity=192, ranked=True)`。
[相机和视差条件](rectified.md)不变。只有通过双向核验和整组覆盖检查后才排序。
未指定时保留原次序。所有点的坐标、数量、整组状态和暂缓原因不变，保留 `observed=false`。
排序只在同一对图内有意义。它不给概率、深度或跨帧身份，也不保证任意前缀都能覆盖画面。
取出一部分后，仍需按下游任务复核覆盖、几何和遮挡。

## 排序依据

参考 [Kanade 和 Okutomi 的立体匹配不确定性分析](https://publications.ri.cmu.edu/a-stereo-matching-algorithm-with-an-adaptive-window-theory-and-experiment)。
在小位移近似下，相同的亮度残差，在水平梯度较弱的位置可以对应更大的横向误差。
这里采用固定窗口，只对已有点对排序。窗口和常数来自项目对照实验。

1. 在工作图上读取左图 9×9 窗口，在右图已有的亚像素位置做水平线性插值。取所有窗口的左右
   灰度标准差之比的中位数作为共同增益。标准差下限为 1，增益限制在 0.4 到 2.5。
2. 在中心 5×5 内，设 A 为左侧灰度，B 为乘上增益的右侧灰度。对 A−B 减去本窗口平均值，
   取平均绝对残差 E。对 (A+B)/2 做水平一阶差分，取均方根 G。按 `(E+1)/(G+3)` 升序排列，
   并列保留原顺序。常数以 0 至 255 的灰度为单位。
3. 不用分数增减点，也不回写匹配过程。均匀纹理、沿轮廓的错配和局部光源改变都可能误导排序。

## 如何计分

参考[置信度排序评估](https://mordohai.github.io/public/Hu_EvalutionOfConfidence_PAMI12fin.pdf)
和[多方法比较](https://openaccess.thecvf.com/content_ICCV_2017/papers/Poggi_Quantitative_Evaluation_of_ICCV_2017_paper.pdf)。
基准分别调用默认和排序入口，逐图检查两次的点集合与其他字段完全相同。对照也用这批点，
分别按右图亚像素插值后的 9×9 归一化相关降序、5×5 原始灰度平均绝对差升序排列。

每图先取返回点数的 50%、75%、90% 或 100%，向上取整，再扣除真值不可用的点。
表中为 75% 预算的**水平视差误差大于 1 像素的点数 / 可评分点数**。因此各列预算相同，
可评分数可能不同。三组的相机、分辨率和掩码不同，分别报告。没有候选的图保留为暂缓。

| 数据与用途 | 有候选 / 总对数 | 原顺序 | 相关 | 灰度差 | 局部光度排序 |
|---|---:|---:|---:|---:|---:|
| ETH3D 独立复验 | 25 / 27 | 14 / 2,593 | 8 / 2,696 | 13 / 2,727 | 7 / 2,687 |
| 2021 移动组，方案比较 | 15 / 24 | 285 / 3,074 | 229 / 3,081 | 193 / 3,096 | 202 / 3,089 |
| 2006 变光组，方案比较 | 89 / 105 | 204 / 18,343 | 84 / 18,399 | 215 / 18,324 | 45 / 18,418 |

- **独立复验**。ETH3D 包含 7 个地点。75% 预算共 5,845 个点，排序后有 3,158 个无可用真值。
  超过 2 像素的点从 4 降为 0，超过半像素的点从 55 降为 26。50% 和 90% 预算下超过 1 像素
  的点分别从 8 降为 2、17 降为 12。全用时 7,782 个点中有 3,542 个可评分，19 个超差，排序无影响。
  可评分错误很少，不能据此保证其他相机的误差水平。
- `mean_curve` 对每图可评分点的前 1 至前 N 个分别计算超差率，再对这些比例取均值。
  同地点各图先平均，最后对地点等权。ETH3D 上原顺序 0.607%，局部光度排序 0.265%，
  相关排序 0.154%。不同预算下的最优顺序会变，terrains 的 75% 超差率还从 0 升至约 0.16%。
- **选择过程**。第一版叠加六邻视差分歧，移动组 75% 预算下有 206 点超差，原始灰度差只有 193 点。
  第二版结合全图光度残差和邻域分歧。到变光组比较时，两版分别有 60 和 53 个超差点，
  去掉附加项降至 45 个，因而保留较简单的局部光度排序。两组参与方法选择，不能计入独立复验。
  移动组的灰度差仍略优。变光组最暗的条件下仅 8/21 对有候选，相关排序有 3 个点超差，
  局部光度排序有 9 个。

## 复验和反例

脚本只离线读取[固定文件](../bench/rectified_order_files.csv)，不解压到磁盘。
先准备以下三个目录。复验某一组只需那一组的文件。

- [ETH3D 低分辨率双目训练组](https://www.eth3d.net/datasets)的 `two_view_training.7z`
  和 `two_view_training_gt.7z` 解到同一 ETH 目录。保留 `delivery_area_1l/im0.png` 等相对路径。
  只计 `mask0nocc=255` 且左真值有限的点，使用原始大小，搜索上限 192。
- [Middlebury 2021](https://vision.middlebury.edu/stereo/data/scenes2021/) 的默认视图放在 MOBILE
  下，例如 `artroom1/im0.png`。低通半径 0.65 后从 (1,1) 每两个像素取一样本，左真值同位置除以 2。
  两组 ladder 以实际竖幅为准。使用上限 256。
- [Middlebury 2006](https://vision.middlebury.edu/stereo/data/scenes2006/) 的
  [21 个半分辨率双目多光照压缩包](https://vision.middlebury.edu/stereo/data/scenes2006/HalfSize/zip-2views/)
  原样放在 LAMPS。镜头 1 为 Illum1/Exp2，镜头 5 用同条件、Exp1、Exp0、Illum2/Exp2、Illum3/Exp2。
  以去掉末尾序号的 11 个同名组汇总。使用上限 192，左图标注为 0 时忽略，其余除以 2。
  此组和移动组只计有限且投影在右图范围内的真值，可能包含遮挡点。

```bash
python -m bench.bench_rectified_order ETH --split eth --controls --details
python -m bench.bench_rectified_order MOBILE --split mobile --controls --details
python -m bench.bench_rectified_order LAMPS --split lamps --controls --details
```

`--controls` 在各组的默认图上另测异地点组合、相同输入、左右交换、竖移 ±1 或 ±3 个工作像素。
ETH3D 的 758 组和 2006 的 518 组均暂缓。移动组 664 组中有 6 组竖移一像素后给出候选，
其原图都因行不一致而暂缓。独立使用不限制搜索行的 SIFT 双向最近邻（最多 1,600 个特征，
两向距离比均小于 0.7），对应点纵坐标差的中位数绝对值从约 0.58 至 1.38 降到 0.43 以下。
这与人工移位抵消原有行偏差相符。行检查只能检验输入的图像证据，无法认证标定或识别编辑历史。
不自动平移图像，也不以排序改变暂缓结果。
