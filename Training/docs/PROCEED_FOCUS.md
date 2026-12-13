# 在 proceed 中提交全队防守重心

此改动仅位于 Kernel 的 TrainingBridge 和 Python 训练层。Core、技能、碰撞体、Buff、回合引擎、普通控制台命令及文件快照接口均未修改。

训练模式下，防守阶段不再提供独立的 focus、HelpDefenseSkill 或 GambleStealSkill 操作。proceed 支持如下参数，必须一次覆盖所有实际在场防守球员：

```json
{
  "action_id": "proceed",
  "actor": null,
  "parameters": {
    "defense_foci": [
      {"side": 1, "index": 0, "Mark": true, "BoxOut": false, "Help": false, "Gamble": false},
      {"side": 1, "index": 1, "Mark": false, "BoxOut": true, "Help": true, "Gamble": false}
    ]
  }
}
```

上例需要 1 队正在防守，且 1 号拥有可用协防技能。Help/Gamble 不能在不拥有技能时开启。所有开关必须是 JSON 布尔值；拒绝漏人、重复、对方球员、未知字段、无技能开启等情况，完整校验结束前不改变任何球员状态。

执行时先通过原有 SetDefenseFocus 设置 Mark/BoxOut，通过原有技能 Use/Refresh 启用或关闭 Help/Gamble，确保对应碰撞区域和 Buff 一并正确处理，再执行原有 proceed。整组操作只算一个环境 step，一次返回奖励；原来的刷新和过期规则继续生效。提交前阶段中的移动等操作仍使用当时已有的重心，计划只在 proceed 时应用。

兼容无参数 proceed：省略 defense_foci 表示保持当前配置直接推进。若提供该参数，必须提交完整配置；进攻方不能提供该参数。训练候选会主动生成完整配置。若所有可选位不超过 6 个，枚举所有配置；更大队伍使用当前配置、全关/全开合法位、单比特切换及 32 个随机联合配置，避免指数膨胀。不会自动假设搜索到了全局最优组合。

训练观察里的 feasible 增加 action_semantics=proceed_focus_v1 和 focus_plan 参数描述；普通控制台导出的可行文件仍表达控制台命令，保留独立 focus。这是接口策略区别，不是底层规则改变。

编码版本从 1 升至 2：状态仍 2784 维；动作从 79 维变成 104 维，追加 5 个球员槽位，每槽位为 [present,Mark,BoxOut,Help,Gamble]。省略配置会根据当前状态编码，和显式提交相同配置的编码一致。补零槽位的 present=0。参数 mask 新增 defense_foci 列。

QNetwork 第一层从 2863 个输入变为 2888 个，总参数为 772609。旧 79 维检查点被显式拒绝，不能直接用于新的训练或回放评分；旧实验文件保留，不做静默迁移。可视化查看旧轨迹仍无需加载新模型。

本次只执行测试，没有自动开始新一轮训练。你可以在 Kernel 中 dotnet build，然后在 Training 中启动新模型：

```powershell
python learn.py --output-dir artifacts/learning/proceed-focus-001 --steps 24000 --epsilon-start 0.8 --epsilon-end 0.3 --epsilon-decay-steps 24000 --checkpoint-every 4000
```

不要给此命令传旧版 latest.pt。若需要迁移旧权重，应另外实现显式、可验证的输入层扩展流程。
