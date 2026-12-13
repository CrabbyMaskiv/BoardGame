using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text.Json;

namespace BoardGame.TrainingBridge;

/// <summary>Validate against existing templates, then reuse the shared command dispatcher.</summary>
public sealed class ActionExecutor
{
    private readonly MatchManager manager;
    private readonly CommandDispatcher dispatcher;
    private Action? pendingFocus;
    public ActionExecutor(MatchManager manager, CommandDispatcher dispatcher)
    {
        this.manager = manager;
        this.dispatcher = dispatcher;
    }

    public string Prepare(JsonElement action, bool proceedOnly = false)
    {
        try { return BuildCommand(action, proceedOnly); }
        catch (InvalidActionException) { throw; }
        catch (Exception ex) when (ex is KeyNotFoundException || ex is InvalidOperationException || ex is ArgumentException
            || ex is FormatException || ex is OverflowException)
        { throw new InvalidActionException($"Malformed action: {ex.Message}"); }
    }

    public void Execute(string command)
    {
        pendingFocus?.Invoke();
        pendingFocus = null;
        dispatcher.ExecuteCommand(command);
    }

    private static bool SameActor(JsonElement a, JsonElement b)
    {
        if (a.ValueKind == JsonValueKind.Null || b.ValueKind == JsonValueKind.Null)
            return a.ValueKind == b.ValueKind;
        return a.GetProperty("side").GetInt32() == b.GetProperty("side").GetInt32()
            && a.GetProperty("index").GetInt32() == b.GetProperty("index").GetInt32();
    }

    private string BuildCommand(JsonElement action, bool proceedOnly)
    {
        if (action.ValueKind != JsonValueKind.Object) throw new InvalidActionException("Expected action object");
        if (action.EnumerateObject().Any(p => p.Name is not ("action_id" or "actor" or "parameters")))
            throw new InvalidActionException("Unknown action field");
        string id = action.GetProperty("action_id").GetString()!;
        if (proceedOnly && id != "proceed")
            throw new InvalidActionException("Phase action limit reached; submit proceed");
        var actor = action.GetProperty("actor");
        pendingFocus = null;
        using var document = JsonDocument.Parse(DefenseFocusPlan.Templates(manager, manager.currentTurnSide,
            proceedOnly: proceedOnly));
        var templates = document.RootElement.GetProperty("actions");
        var matches = templates.EnumerateArray().Where(t => t.GetProperty("action_id").GetString() == id
            && SameActor(t.GetProperty("actor"), actor)).ToArray();
        if (matches.Length != 1) throw new InvalidActionException("Action is not currently feasible for this actor");
        var template = matches[0];
        var specs = template.GetProperty("parameters").EnumerateArray().ToArray();
        var values = action.TryGetProperty("parameters", out var parameters)
            ? parameters.EnumerateObject().ToDictionary(p => p.Name, p => p.Value)
            : new Dictionary<string, JsonElement>();
        if (values.Keys.Any(k => !specs.Any(p => p.GetProperty("name").GetString() == k)))
            throw new InvalidActionException("Unknown action parameter");

        string command = template.GetProperty("command").GetString()!;
        var tokens = new List<string> { command };
        if (actor.ValueKind != JsonValueKind.Null && command != "pass")
            tokens.Add(actor.GetProperty("index").GetInt32().ToString(CultureInfo.InvariantCulture));
        if (command == "custom") tokens.Add(template.GetProperty("skill_id").GetString()!);
        bool omitted = false;
        foreach (var spec in specs)
        {
            string name = spec.GetProperty("name").GetString()!;
            if (!values.TryGetValue(name, out var value))
            {
                if (!spec.GetProperty("optional").GetBoolean())
                    throw new InvalidActionException($"Missing parameter: {name}");
                omitted = true;
                continue;
            }
            if (omitted) throw new InvalidActionException("Only trailing optional parameters can be omitted");
            switch (spec.GetProperty("kind").GetString())
            {
                case "focus_plan": pendingFocus = DefenseFocusPlan.Prepare(manager, value); break;
                case "continuous":
                    double number = value.GetDouble();
                    double min = spec.GetProperty("min").GetDouble(), max = spec.GetProperty("max").GetDouble();
                    if (!double.IsFinite(number) || !float.IsFinite((float)number) || number < min || number > max
                        || (number == min && !spec.GetProperty("min_inclusive").GetBoolean())
                        || (number == max && !spec.GetProperty("max_inclusive").GetBoolean()))
                        throw new InvalidActionException($"Parameter outside bounds: {name}");
                    float converted = (float)number;
                    if (converted == 0 && number != 0)
                        throw new InvalidActionException($"Parameter is too small for the engine: {name}");
                    tokens.Add(converted.ToString("R", CultureInfo.InvariantCulture));
                    break;
                case "player":
                    if (!spec.GetProperty("targets").EnumerateArray().Any(t => SameActor(t, value)))
                        throw new InvalidActionException($"Illegal target: {name}");
                    tokens.Add(value.GetProperty("index").GetInt32().ToString(CultureInfo.InvariantCulture));
                    break;
                case "enum":
                    string text = value.GetString()!;
                    if (!spec.GetProperty("values").EnumerateArray().Any(v => v.GetString() == text))
                        throw new InvalidActionException($"Illegal option: {name}");
                    tokens.Add(text);
                    break;
                case "boolean": tokens.Add(value.GetBoolean() ? "on" : "off"); break;
                default: throw new InvalidOperationException("Unsupported template parameter kind");
            }
        }
        return string.Join(" ", tokens);
    }
}
