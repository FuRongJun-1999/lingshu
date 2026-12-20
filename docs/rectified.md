# 已校正左右相机的稀疏匹配

当两个同步相机存在水平基线，近处和远处物体可以有不同的水平位移。
只有已经去畸变、完成极线校正、两边同尺寸且可见目标满足正视差的左右图，才适合这个入口。
参数为原图上水平视差 `x左 − x右` 的搜索上限，按相机标定和使用距离设置。
普通相机的两次拍摄仍用[跨视角核验](cross_view.md)。

```bash
python -m lingshu.world.recon.cross_view left.png right.png --rectified 192 --pairs
```

Python 接口为 `lingshu.world.recon.cross_view.match_rectified(left, right, max_disparity=192)`。
使用 `.[world]` 的 NumPy 和 Pillow，输入 uint8 灰度或 RGB。原图尺寸限制与普通入口相同。
工作图长边至多 1024，短边至少 48，按工作图横向缩放比向下取整后的搜索上限须在 8 至 256，
且原始上限必须小于图宽。模式与 `--roi` 互斥。未指定 `--rectified` 时仍走原流程。

- `candidate` 给出原始像素坐标 `[x左, y左, x右, y右]`，首像素中心为 (0,0)。
  命令行默认只报告对数，`--pairs` 展开明细。亚像素修正只沿水平方向进行。
  当下游只能复核部分点对时，可在 `--pairs` 后加 [`--ranked`](rectified_order.md)，优先列出局部
  光度较稳定的点对。默认顺序不变，截取子集后应重新检查覆盖。
- `deferred` 时点对为空。检查 `reason`，例如行间证据不足、垂直错位、互检后点数太少或分布过窄。
  `metrics` 记录实际执行过的检查。一个点对通过，不意味其深度一定正确。
- 始终保留 `observed=false`。不输出单应矩阵、身份、相机位姿或米制深度，不替调用方确认标定、同步
  或新增观测。零视差、负视差、刚好落在搜索边界的解均不采用。反光、重复图案、半像素混叠、
  遮挡和运动仍会造成漏检或错配。需要定位或测距时应按标定、重投影和独立观测继续验证。

## 方法

参考 [Zabih 和 Woodfill 的 Census 变换](https://mlanthology.org/eccv/1994/zabih1994eccv-non/)、
[立体匹配的光度差异对照](https://pubmed.ncbi.nlm.nih.gov/19574620/)与
[空间分布选点](https://cs.nyu.edu/~fergus/teaching/comp_photo/readings/BrownSzeliskiWinder2005-MOPs.pdf)。
以下为本项目的组合与经验判据。

1. 沿用 Harris。最多从 4,000 个角点按响应排序、四象限纹理均衡度和梯度强度选出 500 个。
   12×8 格中每格上限 20，避免整幅图的预算集中在同一纹理。右图沿行搜索，无需右图也检测到角点。
2. 在匹配筛选之前，取至多 64 个点，分别在目标行和上下各两行计算 9×9 零均值归一化相关。
   至少需要 12 个有区分度的行投票，目标行至少 8 票且过半。先强制同一行再检查幸存者会产生选择偏差。
3. 正负两个方向及零位移都参与竞争。代价为 `1 − 相关系数 + 0.6 × Census 不同位比例`。
   两边纹理标准差至少 6、相关至少 0.86、最优点唯一。对相隔超过两像素的备选，
   同时要求代价比小于 0.8 和代价差大于 0.08。仅在平滑相关项上做三点二次插值。
4. 反向搜回的视差与正向相差至多一像素。在相距大于 2 且不超过 42 个工作像素的邻点中，
   至少两个的视差与该点相差小于 3 像素，且这样的邻点占比至少四分之一。只筛选，不平均跨越深度
   边界的值，不填补空白。两幅图都要有足够的二维覆盖，至少保留 12 个点才给候选。

## 复验

从 [Middlebury v3](https://vision.middlebury.edu/stereo/submit3/) 下载原始
`MiddEval3-data-Q.zip` 和 `MiddEval3-GT0-Q.zip` 至 DIR，不解压。仅用公开的 trainingQ。
额外组从 [Middlebury 2014](https://vision.middlebury.edu/stereo/data/scenes2014/) 的 13 个
additional 数据集选择 perfect 版本，将[清单](../bench/rectified_scenes.csv)中的文件按路径存放至 EXTRA。
基准按摘要检查，离线读取，不下载素材。各方法均为左图至多 500 个查询点，水平搜索上限统一取 192。
实际图像匹配结束后才读入真值。以下是稀疏点的水平视差检查，与官方稠密排行榜指标不同。

```bash
python -m bench.bench_rectified DIR --split dev --all-others
python -m bench.bench_rectified DIR --split held --all-others --details
python -m bench.bench_rectified EXTRA --split extra --all-others --details
python -m bench.bench_rectified EXTRA --split exposure --all-others
python -m bench.bench_rectified EXTRA --split lighting --all-others
```

训练图中的开发组 6 对属于 4 个场景，诊断组 `held` 9 对属于 8 个场景。变光、曝光、校正版本不跨组。
两组仅对左图 `mask0nocc=255` 且视差有限的点计分。在诊断组，直接 HOG 的 1 像素内正确数为
1,557，超差 258。沿行双向匹配初版为 1,876 和 115。发现 Shelves 一景占 69 个超差点后增加分格上限，
该景降至 25 个，总计变为 1,891 和 87。代价是开发组的正确点数由 1,645 降至 1,502，仍高于直接
HOG 的 1,157。两组均参与诊断，不再用于独立验收。

**冻结后额外 13 个场景**使用原始左右图，高斯低通半径 1.1 后每四像素取一个样本，首点为 (2,2)。
从原始视差图同一坐标抽样，除以 4。没有用非遮挡掩码，计入所有有限、投影在右图范围内的视差，
可能包含遮挡点。不能把两个基准的统计量相加。表中单位为四分之一分辨率的像素。

| 方法 | 返回点 | 未评分 | 误差 ≤ 1 | 误差 > 1 | 其中 > 2 |
|---|---:|---:|---:|---:|---:|
| 直接 HOG | 2,750 | 216 | 1,793 | 741 | 553 |
| HOG 加行差与视差限制 | 2,428 | 167 | 1,751 | 510 | 339 |
| 同样分格选点的 HOG 加限制 | 2,512 | 114 | 1,896 | 502 | 295 |
| 稀疏双目 | 2,986 | 120 | 2,589 | 277 | 201 |

13 对均有候选。在 156 对异场景组合、左右交换、相同输入、竖直错开 ±1 或 ±3 像素的共
234 组对照中未给出候选。对 Backpack、Couch、Sticks、Sword2 另测右相机的曝光或光源变化。
换曝光 4 对均有候选，656 个点误差不超过 1 像素，71 个超差，30 个未评分。
换光源仅 Couch 通过，其余 3 对暂缓。该四景对照不能外推到任意光照、平移或同步条件。
