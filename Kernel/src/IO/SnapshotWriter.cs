using System;
using System.Collections.Generic;
using System.IO;
using System.Text;
using System.Linq;
using System.Text.Json;
using System.Globalization;
using System.Text.RegularExpressions;

namespace BoardGame;

/// <summary>
/// 把场面状态与可行技能清单实时写入工作目录下的文本文件（供 AI bot 读取）。
/// 写入失败仅打印提示，不中断游戏。
/// </summary>
public static class SnapshotWriter
{
    public const string GameStateFile = "game_state.json";
    public const string FeasibleSkillsFileA = "feasible_skills_A.json";
    public const string FeasibleSkillsFileB = "feasible_skills_B.json";

    /// <summary>三份文件共享快照编号；读者必须检查编号一致。</summary>
    public static void WriteAll(MatchManager m)
    {
        try
        {
            string id = Guid.NewGuid().ToString("N");
            var stateJson = SerializeState(m, id);
            var sideA = SerializeFeasible(m, 0, id);
            var sideB = SerializeFeasible(m, 1, id);
            WriteAtomic(GameStateFile, stateJson);
            WriteAtomic(FeasibleSkillsFileA, sideA);
            WriteAtomic(FeasibleSkillsFileB, sideB);
        }
        catch (Exception ex)
        {
            Console.WriteLine($"Error writing snapshot: {ex.Message}");
        }
    }

    private static void WriteAtomic(string path, string json)
    {
        string temporary = path + "." + Guid.NewGuid().ToString("N") + ".tmp";
        try
        {
            File.WriteAllText(temporary, json, new UTF8Encoding(false));
            File.Move(temporary, path, overwrite: true);
        }
        finally
        {
            if (File.Exists(temporary)) File.Delete(temporary);
        }
    }

    public static string SerializeFeasible(MatchManager m, int side, string? snapshotId = null)
    {
        var actions = new List<object>();
        if (side == m.currentTurnSide)
        {
            for (int i = 0; i < m.Players[side].Length; i++)
            {
                var player = m.Players[side][i];
                if (player == null) continue;
                void Add(string id, string command, string? skillId, ISkill skill)
                {
                    if (!skill.Feasible()) return;
                    actions.Add(new
                    {
                        action_id = id, command, actor = new { side, index = i }, skill_id = skillId,
                        parameters = skill.Parameters.Select(p => ParameterSnapshot(p, m, side)).ToArray()
                    });
                }
                foreach (var (command, skill) in player.CommandableSkills()) Add(command, command, null, skill);
                foreach (var entry in player.CustomSkills) Add(entry.Key, "custom", entry.Key, entry.Value);
                if (side != m.currentOffenseSide)
                    actions.Add(new
                    {
                        action_id = "focus", command = "focus", actor = new { side, index = i },
                        skill_id = (string?)null,
                        parameters = new object[]
                        {
                            new { name = "focus", kind = "enum", optional = false, values = new[] { "Mark", "BoxOut" } },
                            new { name = "enabled", kind = "boolean", optional = false }
                        }
                    });
            }
            actions.Add(new { action_id = "proceed", command = "proceed", actor = (object?)null,
                skill_id = (string?)null, parameters = Array.Empty<object>() });
        }
        return JsonSerializer.Serialize(new
        {
            schema_version = 2, snapshot_id = snapshotId, side,
            current_turn_side = m.currentTurnSide, current_offense_side = m.currentOffenseSide,
            is_current_turn = side == m.currentTurnSide, actions
        }, new JsonSerializerOptions { WriteIndented = true });
    }

    private static object ParameterSnapshot(SkillParameter p, MatchManager m, int side)
    {
        if (p.Name is "j" or "target" or "defender")
        {
            int targetSide = p.Name == "j" ? side : 1 - side;
            var indices = p.Pattern == "opponent-index"
                ? Enumerable.Range(0, m.Players[targetSide].Length).Where(i => m.Players[targetSide][i] != null).ToArray()
                : p.Pattern == "(none)" ? Array.Empty<int>()
                : p.Pattern.Trim('(', ')').Split('|').Select(v => int.Parse(v, CultureInfo.InvariantCulture)).ToArray();
            return new { name = p.Name, kind = "player", optional = p.Optional, note = p.Note,
                targets = indices.Select(index => new { side = targetSide, index }).ToArray() };
        }
        var range = Regex.Match(p.Pattern, @"^([\[(])(-?\d+(?:\.\d+)?)-(-?\d+(?:\.\d+)?)([\])])$");
        if (!range.Success) throw new InvalidOperationException($"Unsupported parameter: {p.Name}={p.Pattern}");
        return new
        {
            name = p.Name, kind = "continuous", optional = p.Optional, note = p.Note,
            min = double.Parse(range.Groups[2].Value, CultureInfo.InvariantCulture),
            max = double.Parse(range.Groups[3].Value, CultureInfo.InvariantCulture),
            min_inclusive = range.Groups[1].Value == "[", max_inclusive = range.Groups[4].Value == "]"
        };
    }

    /// <summary>纯序列化入口；引用使用队伍和槽位，不递归序列化 Player 对象。</summary>
    public static string SerializeState(MatchManager m, string? snapshotId = null, bool includeShotEstimates = true)
    {
        var references = new Dictionary<Player, object>();
        for (int side = 0; side < m.Players.Length; side++)
            for (int index = 0; index < m.Players[side].Length; index++)
                if (m.Players[side][index] is Player player)
                    references[player] = new { side, index };

        object? Reference(Player? player) =>
            player != null && references.TryGetValue(player, out var reference) ? reference : null;

        object? PlayerSnapshot(Player? player, int side, int index)
        {
            if (player == null) return null;
            return new
            {
                side,
                index,
                name = player.name,
                position = new { x = player.transform.x, y = player.transform.y },
                direction_rad = player.transform.angle,
                mobility = player.mobility,
                max_mobility = player.maxMobility,
                has_moved_this_turn = player.hasMovedThisTurn,
                is_shooting = player.isShooting,
                shot_estimate = includeShotEstimates && player.isShooting ? ShotEstimate.Calculate(player) : null,
                is_blocking = player.isBlocking,
                is_passing = player.isPassing,
                is_screening = player.Screen.isActive,
                stamina = player.stamina,
                stamina_max = player.staminaMax.GetModifiedValue(),
                has_ball = player.hasBall,
                speed_up_angle_rad = player.speedUpMarker == null ? (float?)null : player.speedUpMarker.angle,
                off_balance = player.offBalanceCount,
                defense_foci = player.ActiveDefenseFoci.OrderBy(f => f).Select(f => f.ToString()).ToArray(),
                matchup_target = Reference(player.matchup),
                // 自定义传球有独立目标；结算后不导出旧引用。
                pass_target = player.isPassing ? Reference((player.PendingPass ?? player.Pass).target) : null,
                abilities = new
                {
                    shooting = player.shooting.GetModifiedValue(),
                    vertical = player.vertical.GetModifiedValue(),
                    lateral = player.lateral.GetModifiedValue(),
                    physicality = player.physicality.GetModifiedValue(),
                    handling = player.handling.GetModifiedValue(),
                    speed = player.speed.GetModifiedValue()
                },
                feasible_skills = player.CommandableSkills().ToDictionary(s => s.Command, s => s.Skill.Feasible()),
                custom_skills = player.CustomSkills.ToDictionary(s => s.Key, s => s.Value.Feasible()),
                // 包括永久和限时 Buff；类型存在不代表其条件效果此刻生效。
                buffs = player.Buffs.Select(buff => new
                {
                    type = buff.GetType().FullName,
                    stacks = buff.StackCount,
                    active_count = buff.ActiveCount,
                    turns_left = player.GetBuffTurnsLeft(buff)
                }).ToArray()
            };
        }

        var snapshot = new
        {
            schema_version = 2,
            snapshot_id = snapshotId,
            score = m.Score,
            current_turn_side = m.currentTurnSide,
            current_offense_side = m.currentOffenseSide,
            shot_clock = m.ShotClock,
            teams = m.Players.Select((players, side) => new
            {
                side,
                players = players.Select((player, index) => PlayerSnapshot(player, side, index)).ToArray()
            }).ToArray()
        };
        return JsonSerializer.Serialize(snapshot, new JsonSerializerOptions
        {
            WriteIndented = true, PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower
        });
    }

}
