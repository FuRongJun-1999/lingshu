# 数值不可用的预测验证

UnifiedWorldModel.verify 与 core.world_model("verify") 仅对目标时刻匹配、三轴坐标有限、
bound 有限且非负、距离可表示的项计分。无效项保留 pending，不进入命中率分母。

unverifiable_reason 区分 invalid_observation、invalid_prediction、invalid_bound 与
unrepresentable_distance。验证返回里的坏坐标/bound 为 None，原缓存与历史读数保持原样。
有限统计的求和溢出采用缩放均值；正常路径、缺失/陈旧观测闸与原阈值保留。

pending 不代表预测命中或失败。该接口不修复坏轨迹、不改变原观测接收规则，
对验证返回的严格 JSON 检查不等于原始 perceive/history 全部可严格编码。
[固定提交复跑、变异及未测边界](testing/world-verify-finite-evidence-20261028.md)。

## 多个预测同时等待观测

在同一个模型上连续调用 `generate(horizon=3)` 和 `generate(horizon=1)` 后，两个目标时刻都可以核验。
`verify_due()` 返回当前观测时刻到期的每一笔预测，记录发出时刻、目标时刻、时距、误差和缺测项。
身体入口为 `engine.world_model("verify_due")["verify_due"]`。没有到期预测时 `forecasts` 为空列表。

`verify()` 仍只给一份汇总。同一观测有多笔到期时取最近发出的那笔，刚在本时刻发出新预测时沿用陈旧观测标记。
`verify_due()` 在本时刻生成新预测前后均可重复读取。同一发出时刻和目标时刻重复生成时，保留最后一次成功结果。
回执只使用目标时刻的观测，缺席的实体保留 pending。下一次观测会清理已经过期的预测，跨过的观测时刻不会补分。
待核验预测仅保存在当前模型内存中，重载经验时清空。反事实分支的预测留在分支内。
