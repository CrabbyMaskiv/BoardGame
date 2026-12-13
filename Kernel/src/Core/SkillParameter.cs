namespace BoardGame;

/// <summary>技能参数的声明式描述，用于生成 AI bot 的可行技能清单。</summary>
public class SkillParameter
{
    /// <summary>参数名，如 "dist"。</summary>
    public string Name { get; init; }

    /// <summary>类似 regex 的取值范围，如 "[0-5]"、"(0|1|2)"。</summary>
    public string Pattern { get; init; }

    /// <summary>是否可省略。</summary>
    public bool Optional { get; init; }

    /// <summary>补充说明（单位、前提条件等），可空。</summary>
    public string Note { get; init; }
}
