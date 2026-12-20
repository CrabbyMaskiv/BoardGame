using System;
using System.Globalization;
using System.Text.Json;

namespace BoardGame.TrainingBridge;

public static class TrainingHost
{
    public static int Run()
    {
        CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
        CultureInfo.CurrentUICulture = CultureInfo.InvariantCulture;
        var output = Console.Out;
        Console.SetOut(Console.Error); // Includes logs from the shared command dispatcher and skills.
        long lastRequestId = 0;
        Formation Choose(object context)
        {
            output.WriteLine(JsonSerializer.Serialize(new { protocol_version = Protocol.Version,
                request_id = lastRequestId, setup = context }, Protocol.Json));
            using var reply = JsonDocument.Parse(Console.ReadLine() ?? throw new System.IO.EndOfStreamException());
            if (reply.RootElement.GetProperty("request_id").GetInt64() != lastRequestId)
                throw new ArgumentException("Mismatched formation request");
            return reply.RootElement.GetProperty("formation").Deserialize<Formation>(Protocol.Json)
                ?? throw new ArgumentException("Missing formation");
        }
        var adapter = new GameAdapter(Choose);
        string? line;
        while ((line = Console.ReadLine()) != null)
        {
            long? id = null;
            bool mutating = false;
            try
            {
                var request = JsonSerializer.Deserialize<Request>(line, Protocol.Json)
                    ?? throw new ArgumentException("Expected request object");
                id = request.RequestId;
                if (request.RequestId <= lastRequestId) throw new ArgumentException("request_id must increase; requests cannot be replayed");
                lastRequestId = request.RequestId;
                object result;
                switch (request.Command)
                {
                    case "sample_setup":
                        mutating = true;
                        result = adapter.Initialize(request.Seed, request.Config ?? new TrainingConfig(), sample: true);
                        break;
                    case "initialize":
                        mutating = true;
                        result = adapter.Initialize(request.Seed, request.Config ?? new TrainingConfig());
                        break;
                    case "step":
                        mutating = true;
                        result = adapter.Step(request.Action);
                        break;
                    case "close":
                        Reply(new { closed = true });
                        return 0;
                    default: throw new ArgumentException("Unknown command");
                }
                Reply(result);
            }
            catch (Exception ex)
            {
                bool fatal = mutating && ex is not InvalidActionException;
                output.WriteLine(JsonSerializer.Serialize(new
                {
                    protocol_version = Protocol.Version, request_id = id, ok = false,
                    error = new { code = ex is InvalidActionException ? "invalid_action" : "request_error", message = ex.Message, fatal }
                }, Protocol.Json));
                output.Flush();
                if (fatal) return 1;
            }

            void Reply(object result)
            {
                output.WriteLine(JsonSerializer.Serialize(new { protocol_version = Protocol.Version, request_id = id, ok = true, result }, Protocol.Json));
                output.Flush();
            }
        }
        return 0;
    }
}
