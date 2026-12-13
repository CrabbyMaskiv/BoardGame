using System.Collections.Generic;

namespace BoardGame;

public interface ISkill
{
    /// <summary>
    /// 该技能的基础行动力消耗（配置值）
    /// </summary>
    float BaseMobilityCost { get; }

    /// <summary>
    /// 该技能的行动力消耗属性，可以添加Modifier来动态调整
    /// </summary>
    Attribute<float> MobilityCost { get; }

    void Use(params object[] args);
    void Refresh();
    bool Feasible();

    /// <summary>
    /// 上次 Feasible() 返回 false 的原因。Feasible() 不再打印到控制台，失败原因由此属性传出。
    /// </summary>
    string LastFailReason { get; }

    /// <summary>
    /// 参数清单（自描述），供 AI bot 输入参考；无参数技能返回空列表。
    /// </summary>
    IReadOnlyList<SkillParameter> Parameters { get; }
}
