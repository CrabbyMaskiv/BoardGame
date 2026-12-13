using System;
using System.Linq;
using System.Collections.Generic;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace BoardGame.TrainingBridge;

/// <summary>Training-only macro action. Core game rules and console commands stay unchanged.</summary>
public static class DefenseFocusPlan
{
    public static string Templates(MatchManager m, int side, string? snapshotId = null, bool proceedOnly = false)
    {
        var root = JsonNode.Parse(SnapshotWriter.SerializeFeasible(m, side, snapshotId))!;
        var actions = root["actions"]!.AsArray();
        var special = m.Players[side].SelectMany(p => p.CustomSkills)
            .Where(kv => kv.Value is HelpDefenseSkill or GambleStealSkill).Select(kv => kv.Key).ToHashSet();
        foreach (var action in actions.ToArray())
        {
            string id = action!["action_id"]!.GetValue<string>();
            if (id == "focus" || special.Contains(id) || (proceedOnly && id != "proceed"))
                actions.Remove(action);
        }
        if (side == m.currentTurnSide && side != m.currentOffenseSide)
        {
            var players = new JsonArray();
            for (int i = 0; i < m.Players[side].Length; i++)
            {
                var p = m.Players[side][i];
                if (p == null) continue;
                players.Add(new JsonObject { ["side"] = side, ["index"] = i,
                    ["allow_help"] = p.CustomSkills.Values.Any(s => s is HelpDefenseSkill && s.Feasible()),
                    ["allow_gamble"] = p.CustomSkills.Values.Any(s => s is GambleStealSkill && s.Feasible()) });
            }
            var proceed = actions.First(a => a!["action_id"]!.GetValue<string>() == "proceed")!;
            proceed["parameters"]!.AsArray().Add(new JsonObject {
                ["name"] = "defense_foci", ["kind"] = "focus_plan", ["optional"] = true, ["players"] = players });
        }
        root["action_semantics"] = "proceed_focus_v1";
        return root.ToJsonString();
    }

    public static Action Prepare(MatchManager m, JsonElement plan)
    {
        if (m.currentTurnSide == m.currentOffenseSide || plan.ValueKind != JsonValueKind.Array)
            throw new InvalidActionException("defense_foci requires a defense proceed and a full player array");
        var commands = new List<Action>();
        var seen = new HashSet<int>();
        foreach (var item in plan.EnumerateArray())
        {
            if (item.EnumerateObject().Count() != 6 || item.EnumerateObject().Any(p => p.Name is not ("side" or "index" or "Mark" or "BoxOut" or "Help" or "Gamble")))
                throw new InvalidActionException("Focus entry requires side,index,Mark,BoxOut,Help,Gamble");
            int index = item.GetProperty("index").GetInt32();
            if (item.GetProperty("side").GetInt32() != m.currentTurnSide || index < 0 || index >= m.Players[m.currentTurnSide].Length || !seen.Add(index))
                throw new InvalidActionException("Invalid or duplicate focus player");
            var p = m.Players[m.currentTurnSide][index];
            if (p == null) throw new InvalidActionException("Empty focus player");
            bool mark = item.GetProperty("Mark").GetBoolean(), box = item.GetProperty("BoxOut").GetBoolean();
            bool help = item.GetProperty("Help").GetBoolean(), gamble = item.GetProperty("Gamble").GetBoolean();
            var helpers = p.CustomSkills.Values.OfType<HelpDefenseSkill>().ToArray();
            var gamblers = p.CustomSkills.Values.OfType<GambleStealSkill>().ToArray();
            if ((help && !helpers.Any(s => s.Feasible())) || (gamble && !gamblers.Any(s => s.Feasible())))
                throw new InvalidActionException("Player does not have the requested feasible focus skill");
            commands.Add(() => {
                p.SetDefenseFocus(EDefenseFocus.Mark, mark);
                p.SetDefenseFocus(EDefenseFocus.BoxOut, box);
                foreach (var s in helpers) { if (help) s.Use(); else s.Refresh(); }
                foreach (var s in gamblers) { if (gamble) s.Use(); else s.Refresh(); }
            });
        }
        if (seen.Count != m.Players[m.currentTurnSide].Count(p => p != null))
            throw new InvalidActionException("Focus plan must include every defender exactly once");
        return () => { foreach (var command in commands) command(); };
    }
}
