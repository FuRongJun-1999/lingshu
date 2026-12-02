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

`target` 按初始画面选 `left` 或 `right`。`target_motion` 默认为 `stationary`，设为 `patrol` 时所选标记在模拟平面上往返。`max_steps` 为相机帧数上限，默认 12，可设 1 到 120。`occluded_frames` 指定在动作后遮住目标的帧，从 1 开始计数。

说“靠近右边往返移动的标记，最多 24 帧”。七层循环从相机观测推演目标下一帧的位置，比较东西南北和原地五个动作。`first_action_changed_by_forecast` 保留第一次因推演而选了不同动作的记录，没有发生时为 `null`。这个场景中，从第 4 帧的当前位置选会向东，推演第 5 帧后选了向南。预测位置为 `[18, 1.5, 14.5312]`，第 5 帧实测为 `[18, 1.5, 14.5]`。记录中的 `prediction.candidates` 包含各动作推演出的身体位置及其到预测目标的距离，单位为场景单位。

说“靠近右边静止的标记，只给 7 帧，第 6 帧遮住它”。第 7 帧重新看见原目标，身体和目标同帧实测重合，回执为 `reached`。第 6 帧的动作仍保留在 `unverified_action_frames`。`unobserved_frames` 记录看不见目标的帧，`body_unobserved_frames` 记录看不见身体的帧。`last_measured_distance` 取第 1 帧起最近一次同时看见两者的距离并注明帧号。尚无同时观测时为 `null`。预算内没有观测到重合时返回 `step_limit`。

安装 `pytest` 后，在仓库根运行 `python -m pytest -q tests/test_dsh_visual_approach.py` 可从 MCP 客户端复跑握手、左右目标、巡逻目标及参数拒绝。
