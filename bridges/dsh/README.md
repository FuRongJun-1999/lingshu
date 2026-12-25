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

问“这次预测比沿用目标上次位置准多少”可以查看 `forecast_quality`。`overall` 汇总已经发出的单步目标预测，`by_group` 按 `cold_start` 和 `model_ready` 给出样本数与配对误差。`frames_without_action_forecast` 记录行动端等待新观测、没有发出预测的帧。只要核验帧看见目标，就可以核对目标位置；核验身体到目标的距离还需要同帧看见身体。[误差口径与录像评估](../../docs/visual_forecast_evaluation.md)

在 24 帧预算的巡逻示例中，第 22 帧到达。15 次目标预测有后续目标读数，平均误差为 0.209 个场景单位，原地基线为 0.500；另有 7 帧没有行动预测。静止目标的第 6 帧遮挡示例有 5 次核验、1 次目标缺测和 1 帧没有行动预测，原地基线误差为零时相对分数为 `null`。

## 提前四步规划相遇

默认 `policy="predictive"` 沿用上面的单步预测。想让身体在目标移动时留出相遇的空间，可以说“用四步相遇策略靠近右边巡逻的标记，第 7 帧遮住它”。传给 `approach_target` 的参数如下。

```json
{"target":"right","target_motion":"patrol","policy":"intercept","max_steps":24,"occluded_frames":[7]}
```

每帧推演四步，只执行第一步，再从相机读数重新规划。`intercept_steps` 按帧保存实际动作、实测位置和可见身体像素。`plan.forecast` 是到这帧应当核验的第一步预测，`plan.verification` 给出目标、身体及像素误差。第 7 帧看不到目标，目标误差为 `null`。第 8 帧没有新动作，`plan` 为 `null`，曝光后重获目标。第 9 帧主动等待（`stay`），第 10 帧向东到达。`forecast_quality` 按预测依据分组，单步策略专用的 `first_action_changed_by_forecast` 为 `null`。[四步规划与核验方法](../../docs/testing/world-video-native/visual-intercept.md)

## 全程动作对照

调用 `approach_target` 时传入 `compare_current=true`、`target_motion="patrol"` 和 `max_steps=24`，可以从同一初始画面分别执行两条策略。`trials.predictive` 按下一帧预测选动作，`trials.current_position` 每次追向自己相机刚看见的位置。两条轨迹各自运行到相机确认到达或耗尽帧数。`actions` 和 `observed_distances` 按帧对应，距离缺测记为 `null`。

运行 `python bench/compare_visual_actions.py --full` 可复算左右两侧的静止和巡逻场景。在这四次模拟中，两种策略都到达目标。静止目标各用 6 帧，巡逻目标各用 22 帧。两个巡逻场景都是第 5 帧首次出现分歧，预测策略当步的实测距离较短。

同样的无外加遮挡巡逻对照，增加 `policy="intercept"` 后，`trials.intercept` 第 10 帧到达，`trials.current_position` 第 22 帧到达。可查看 `trials.intercept.intercept_steps` 核对每一步。两个分支各自重新拍摄，遮挡条件变化时到达帧也可能变化。
