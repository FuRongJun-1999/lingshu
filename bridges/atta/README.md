# Atta 轮外几何先验与 DSH MCP 桥接

本目录提供纯 Python 标准库实现（零 `atta` / `bpy` / `numpy` / `scipy` / `trimesh` / `lingshu.world` 依赖），用于把 **Atta `1.4.0beta`** 作为轮外（out-of-wheel）MCP 工具与结构化几何先验源接入灵枢（lingshu）。

## 1. Atta 渐进式 4 工具 MCP（轮外接入）

Atta 提供 4 个标准 MCP 工具（按需加载模块，避免默认上下文膨胀）：

- `atta_model`：从 Spec v3 构建、校验、预检或补丁生成模型；
- `atta_inspect`：测量几何事实（`atta.facts/v1`）、三态核验（`pass`/`degraded`/`fail`）与预览；
- `atta_deliver`：按 receipt 契约导出 `.glb` / `.3mf` / `.stl` / `.obj` 等交付件；
- `atta_module`：按需懒加载扩展模块（如 `assembly`、`solver`、`sculpt`、`perception`、`seeds`、`design`、`blender_studio`）。

在 DSH profile 的 `cordis.patch.yml` 中追加以下条目（将 `command` 替换为本机 Atta 虚拟环境解释器路径，仅需核心能力时保持 `--profile core`，需全量模块时改为 `--profile full`）：

```yaml
- insert:
    - id: mcp-atta-geometry
      name: '@deepseek-ai/dsh-mcp-client'
      config:
        serverName: atta
        transport: stdio
        command: '/path/to/atta-venv/bin/python'
        args: ['-I', '-X', 'utf8', '-m', 'atta.agent.mcp', '--profile', 'core']
```

也可用 `bridges.atta.priors` 直接生成配置字典或 YAML：

```python
from bridges.atta.priors import dsh_mcp_patch_config, format_dsh_mcp_yaml

patch = dsh_mcp_patch_config("/path/to/atta-venv/bin/python", profile="core")
yaml_text = format_dsh_mcp_yaml(
    "/path/to/atta-venv/bin/python",
    profile="full",
    atta_home="/path/to/atta_home",
)
```

## 2. P4 / P5 契约对齐与先验纪律（`kind="prior"`）

`bridges/atta/priors.py` 将 Atta `inspect` 输出或独立的 `atta.facts/v1` 测量卡转换为灵枢世界模型接口契约（`docs/world_model/世界模型_接口契约_v1.0.md`）：

- **严格先验纪律（架构不变量）**：来自 CAD/Spec/Atta 测量卡的几何一律标记为 `evidence.kind = "prior"`、`evidence.verification = "weak"`、`evidence.credibility = {"visual": 0.0, "geometry": round(confidence, 6)}`、`time.observed_tick = None` 与 `attrs.synthetic = True`——**绝不**冒充相机实测 `"observed"`；在 `build_prior_worldstate()` 组装 P5 `worldstate/1` 时强制校验 `stats.n_observed == 0` 且 `stats.n_prior == stats.n_entities`。
- **坐标系与尺度**：将 Atta Z-up（`units="mm"` 按 `1e-3` 缩放为米，`units="m"` 按 `1.0`）通过 `det = +1` 变换 `(x, y, z) -> (x, z, -y)` 转为灵枢右手 Y-up 米制坐标，bbox 尺寸映射为 `(sx * s, sz * s, sy * s)`。
- **确定性身份与哈希**：P4 `eid` 为规范 JSON 的 `e_<sha256[:12]>` 内容摘要（零随机 UUID）；P5 `worldstate/1` 按 `eid` 排序实体，并在剔除 `hash` 字段后对规范序列化（键排序 + 浮点 `round(..., 6)`）计算 `"sha256:..."`。
- **Fail-Closed JSON 读取**：`load_strict_json` 在 `lingshu._local_file` 可导入时复用 `open_regular_file`，在 `-I` 独立桥接运行环境下自动回退到本地普通文件（拒绝符号链接）校验，并拒绝重复键、`NaN`/`Infinity` 以及 `1e999` 溢出浮点。

### 1.4.0beta 开放曲面、材质与布局

- 只有显式 `closed=false` 的测量卡可写 `genus=null`。其余情况要求非负整数，禁止布尔值。可选 `verify.intent` 或 `intent` 仅接受 `manufacture`、`asset`、`scene`、`concept`。
- `attrs` 和 `evidence.provenance` 保留意图、`material_map` 摘要（标签、赋值、数量与摘要哈希）及布局。材质表按面标签索引，可写材质名、十六进制颜色、RGB(A) 或内联 PBR。先验来源固定为 `atta.facts/v1`。
- `layout` 可为有序规则列表或带 `placements` 的布局报告。P5 将 `place_on` 映射为 `on`，将 `next_to` 映射为 `adjacent`。P5 没有朝向枚举，故用权重为零的 `adjacent` 记录承载 `op="facing"`，不推断距离。原操作和 Z-up 参数保留在关系出处中，点目标在关系顶层转成 Y-up 米制坐标。
- 端点按 `eid`、模型 ID 或唯一名称匹配。场景内部件以所属实体为端点，另记 `src_part` 和 `dst_part`。单体 `ground` 只保留在布局中。所有关系均随快照计数和哈希，`stats.n_observed` 始终为零。

## 3. CLI 与 Python API

### CLI

```sh
# 单个 inspect JSON -> P4 entity/1
python -X utf8 -m bridges.atta.priors inspect-to-prior inspect_bracket.json --out prior_entity.json --category mechanical

# 多个 inspect JSON -> P5 worldstate/1（n_observed=0, n_prior=N）
python -X utf8 -m bridges.atta.priors inspect-to-prior inspect_bracket.json inspect_flange.json --worldstate --out prior_worldstate.json

# 输出 DSH cordis.patch.yml 片段
python -X utf8 -m bridges.atta.priors mcp-config --python /path/to/atta-venv/bin/python --profile core --yaml
```

CLI 成功返回退出码 `0` 并输出 `{"ok": true, ...}`；输入或契约校验失败返回退出码 `2` 并输出 `{"ok": false, "error": ...}`（`allow_nan=False`）。

### Python API

- `load_strict_json(path)`
- `facts_to_entity_prior(inspect_doc, *, category="mechanical", mesh_ref=None, tick=0, ts=0.0, confidence=0.5, center_override_m=None)`
- `build_prior_worldstate(entities, *, tick=0, t=0.0, tick_hz=10.0)`
- `dsh_mcp_patch_config(python_exe, *, profile="core", server_name="atta", atta_home=None)`
- `format_dsh_mcp_yaml(python_exe, *, profile="core", server_name="atta", atta_home=None)`
