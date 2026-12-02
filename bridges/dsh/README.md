# DSH 直接驱动视觉行动

在 DSH 里说“靠近右边的目标”，智能体可调用 `mcp__lingshu__approach_target`。每次调用从同一个标定模拟场景重新开始。七层循环自行选动作，通过相机的新画面核验距离，到达目标或用尽帧数后返回。

在仓库根目录用 Python 3.12 或 3.13 的虚拟环境安装身体库和 MCP SDK。

```sh
python -m pip install -e ".[world]" "mcp>=1.30,<2"
```

在 DSH profile 的 `cordis.patch.yml` 中追加以下条目，将 `command` 和脚本路径换成本机的绝对路径。`command` 应指向刚才安装依赖的解释器。

```yaml
- insert:
    - id: mcp-lingshu-body
      name: '@deepseek-ai/dsh-mcp-client'
      config:
        serverName: lingshu
        transport: stdio
        command: /absolute/path/to/venv/bin/python
        args: ['-I', '-X', 'utf8', '/absolute/path/to/lingshu/bridges/dsh/visual_approach.py']
```

`target` 取 `left` 或 `right`。`max_steps` 为相机帧数上限，默认 12，可设 1 到 120。可选的 `occluded_frames` 指定在动作后遮住目标的帧，从 1 开始计数。

例如“靠近右边的目标，在第 2、3 帧遮住它”。这个场景中身体移动 6 步，第 8 帧测得距离为 0。第 2 帧已经执行的动作保留在 `unverified_action_frames` 中，第 2、3 帧都记入 `unobserved_frames`。`last_observation` 和 `last_measured_distance` 各自注明帧号，位置和距离均以模拟场景单位表示。运行用尽帧数时返回 `step_limit`，最后一次实测距离可能早于当前帧，尚无动作后测量时为 `null`。

安装 `pytest` 后，在仓库根运行 `python -m pytest -q tests/test_dsh_visual_approach.py` 可从 MCP 客户端复跑握手、左右目标调用及参数拒绝。
