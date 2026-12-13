using System;
using System.Collections.Generic;

namespace BoardGame;

public class ScreenSkill : ISkill
{
    private readonly Player _player;
    private readonly ScreenCollider _collider;

    public bool isActive { get; private set; }

    public float BaseMobilityCost { get; } = 1f;
    public Attribute<float> MobilityCost { get; }

    public string LastFailReason { get; private set; } = "";

    private static readonly SkillParameter[] StartParameters =
    {
        new SkillParameter { Name = "angle", Pattern = "[0-6.2832]", Optional = true,
            Note = "screen facing angle in radians; defaults to the current heading" }
    };

    public IReadOnlyList<SkillParameter> Parameters => isActive ? Array.Empty<SkillParameter>() : StartParameters;

    internal static bool IsValidAngle(float angle) => float.IsFinite(angle) && angle >= 0 && angle <= 6.2832f;

    internal ScreenSkill(Player player)
    {
        _player = player;
        MobilityCost = new Attribute<float>(BaseMobilityCost);
        _collider = new ScreenCollider(
            player,
            Player.screenColliderWidth,
            Player.screenColliderLength);
        _player.colliders.Add(_collider);
    }

    public bool Feasible()
    {
        if (!isActive)
        {
            if (_player.side != MatchManager.Instance.currentOffenseSide)
            {
                LastFailReason = $"{_player.name} cannot screen while on defense";
                return false;
            }

            if (_player.hasBall)
            {
                LastFailReason = $"{_player.name} cannot screen while holding the ball";
                return false;
            }

            if (_player.mobility < MobilityCost.GetModifiedValue())
            {
                LastFailReason = $"{_player.name} has insufficient mobility to set a screen";
                return false;
            }
        }

        LastFailReason = "";
        return true;
    }

    public void Use(params object[] args)
    {
        if (!Feasible()) return;
        if (isActive)
        {
            if (args.Length != 0) return;
            Disable();
            Console.WriteLine($"{_player.name} exits screen mode");
            return;
        }

        if (args.Length > 1) return;
        if (args.Length == 1)
        {
            float angle = Convert.ToSingle(args[0]);
            if (!IsValidAngle(angle)) return;
            _player.transform.angle = angle % (2 * MathF.PI);
        }
        _player.SpendMobility(MobilityCost.GetModifiedValue());
        isActive = true;
        _collider.Enable();
        Console.WriteLine($"{_player.name} enters screen mode");
    }

    private void Disable()
    {
        isActive = false;
        _collider.Disable();
    }

    public void Refresh()
    {
        Disable();
    }
}
