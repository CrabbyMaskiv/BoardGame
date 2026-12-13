using System;
using System.Collections.Generic;
using System.IO;
using System.Text.Json;
using System.Reflection;
using BoardGame.Buffs;

namespace BoardGame;

#region 配置数据结构

public class PlayerConfigData
{
    public int Shooting { get; set; }
    public int Vertical { get; set; }
    public int Lateral { get; set; }
    public int Physicality { get; set; }
    public int Handling { get; set; }
    public int Speed { get; set; }
    public string Name { get; set; } = "Player";
    public int StaminaMax { get; set; }
    public float MaxMobility { get; set; } = Player.playerMaxMobility;
    public Dictionary<string, int> ProficiencyBonus { get; set; } = new();
    public List<string> Skills { get; set; } = new();
    /// <summary>被动buff类名列表（IBuff实现类，优先使用Player参数的public构造）。</summary>
    public List<string> Buffs { get; set; } = new();
}

#endregion

#region 配置加载器

public static class PlayerConfig
{
    /// <summary>
    /// 从 JSON 文件加载 Player
    /// </summary>
    public static Player LoadFromFile(string filePath)
    {
        string json = File.ReadAllText(filePath);
        var data = JsonSerializer.Deserialize<PlayerConfigData>(json, new JsonSerializerOptions
        {
            PropertyNameCaseInsensitive = true
        });

        if (data == null)
            throw new InvalidOperationException($"Unable to parse config file: {filePath}");

        return CreatePlayer(data);
    }

    /// <summary>
    /// 从 JSON 字符串加载 Player
    /// </summary>
    public static Player LoadFromJson(string json)
    {
        var data = JsonSerializer.Deserialize<PlayerConfigData>(json, new JsonSerializerOptions
        {
            PropertyNameCaseInsensitive = true
        });

        if (data == null)
            throw new InvalidOperationException("Unable to parse JSON config");

        return CreatePlayer(data);
    }

    private static Player CreatePlayer(PlayerConfigData data)
    {
        var player = new Player(
            name: data.Name,
            shooting: data.Shooting,
            vertical: data.Vertical,
            lateral: data.Lateral,
            physicality: data.Physicality,
            handling: data.Handling,
            speed: data.Speed,
            staminaMax: data.StaminaMax,
            maxMobility: Math.Max(1, (int)MathF.Round(data.MaxMobility))
        );

        // 加载特色技能（通过反射创建实例）
        foreach (string skillClassName in data.Skills)
        {
            ISkill skill = CreateSkillInstance(skillClassName, player);
            if (skill != null)
            {
                player.AddCustomSkill(skillClassName, skill);
            }
        }

        // 加载被动buff（通过反射创建实例并挂载到球员身上）
        foreach (string buffClassName in data.Buffs)
        {
            IBuff buff = CreateBuffInstance(buffClassName, player);
            if (buff != null)
            {
                player.AddBuff(buff);
            }
        }

        return player;
    }

    /// <summary>
    /// 通过类名反射创建技能实例
    /// </summary>
    private static ISkill CreateSkillInstance(string className, Player player)
    {
        // 在当前程序集中查找类型
        Type type = Type.GetType(className)
            ?? Assembly.GetExecutingAssembly().GetType(className);

        if (type == null)
            throw new InvalidOperationException($"Skill class not found: {className}");

        if (!typeof(ISkill).IsAssignableFrom(type))
            throw new InvalidOperationException($"{className} does not implement ISkill interface");

        // 尝试用 Player 参数构造
        var ctor = type.GetConstructor(new[] { typeof(Player) });
        if (ctor != null)
            return (ISkill)ctor.Invoke(new object[] { player });

        // 尝试无参构造
        ctor = type.GetConstructor(Type.EmptyTypes);
        if (ctor != null)
            return (ISkill)ctor.Invoke(null);

        throw new InvalidOperationException($"Skill class {className} lacks a suitable constructor (requires Player parameter or parameterless)");
    }

    /// <summary>
    /// 通过类名反射创建buff实例。优先使用public的(Player)构造，
    /// 否则退回无参构造（如ReduceShootCostBuff）。
    /// </summary>
    private static IBuff CreateBuffInstance(string className, Player player)
    {
        Type type = Type.GetType(className)
            ?? Assembly.GetExecutingAssembly().GetType(className);

        if (type == null)
            throw new InvalidOperationException($"Buff class not found: {className}");

        if (!typeof(IBuff).IsAssignableFrom(type))
            throw new InvalidOperationException($"{className} does not implement IBuff interface");

        // 支持 (Player)、无参、(Player, 带默认值参数) 等形态：
        // 每个参数要么是Player（传入球员），要么有默认值。
        foreach (var ctor in type.GetConstructors())
        {
            var ps = ctor.GetParameters();
            var args = new object?[ps.Length];
            bool usable = true;
            for (int i = 0; i < ps.Length; i++)
            {
                if (ps[i].ParameterType == typeof(Player)) args[i] = player;
                else if (ps[i].HasDefaultValue) args[i] = ps[i].DefaultValue;
                else { usable = false; break; }
            }
            if (usable)
                return (IBuff)ctor.Invoke(args);
        }

        throw new InvalidOperationException($"Buff class {className} lacks a suitable constructor (requires Player parameter, parameterless, or default-valued parameters)");
    }
}

#endregion
