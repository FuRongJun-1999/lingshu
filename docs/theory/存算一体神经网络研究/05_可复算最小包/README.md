# 05 可复算最小包（第 150 篇入口）

本包是「能独立复核的最小证据单元」：保留第 150 篇《四位菜单的代价》的复算脚本与冻结 JSON，以及其导入链所需的共享模型（第 36/130/148/149 篇）和第 149 篇轨道/摘要（用于摘要钉住）。不含草稿、大体积的 4 帧计划表（plans4/plans4_menu）、原始项目或其他章节数据。

## 复算命令

在仓库根目录运行：

~~~powershell
python -B -X utf8 docs/theory/存算一体神经网络研究/05_可复算最小包/150_复算/verify.py
~~~

脚本用 16 进程重算全部 3,044 个 S4 轨道在 10 个查询空间下的深度，并验证第 150 篇 6 份冻结 JSON 的规范摘要。预期输出：

~~~text
OK subspaces  c8574f3959734f67
OK venn      8fa59023791ad405
OK augment   e98cbcce09d322bc
OK witness   f63ff8207ab7c616
OK queries   39cdfee30eb39a87
OK summary   f30319107462f905
~~~

（当前环境大约 80 秒；需要 Python 3.12+ 与标准库即可，不重跑项目、不联网。）

## 依赖链（都在本包内）

- `150_复算/verify.py`：读 `150_复算/{subspaces,venn,augment,witness,queries,summary}.json`，并读取 `149_复算/orbits.json` 与 `149_复算/summary.json` 的规范摘要；通过 `importlib` 加载 `149_复算/verify.py` 的共享函数。
- `149_复算/verify.py`：只被当作函数库加载（不执行其 run）；它加载 `148_复算/verify.py` 与 `36_复算/artifact.py`、`130_复算/{model130,small130}.py`。
- `148_复算/verify.py`：提供 response/queries/menu 等基础函数（只执行模块定义，不执行其核验入口）。

## 没有包含什么 / 边界

- **未包含**第 149 篇完整复算所需的 `plans4.json`/`plans4_menu.json`（约 11MB 的 4 帧计划表）；因此 `149_复算/verify.py` 不能在本包内直接独立运行（`150_复算/verify.py` 不运行它，只导入其函数）。第 149/150 篇结论的冻结摘要已由 `149_复算/summary.json` 与第 150 篇 JSON 钉住。
- 未包含 01–149 篇其他章节的复算数据、原始项目接口、草稿与临时产物。
- 本包的结论仍是**有限模型结论**：k=4 候选矩阵、17 状态一位邻域、给定查询空间与静态决策树深度；不是硬件/端到端验证。完整定义与边界见上级目录的 `01_统一模型与定义.md` 与 `02_核心结论与边界.md`。
