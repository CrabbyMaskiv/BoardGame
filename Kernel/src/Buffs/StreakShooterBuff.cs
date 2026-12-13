using System;

namespace BoardGame.Buffs
{
    /// <summary>
    /// 抽风手感（规则书5.9 JR Smith·被动）：每次投篮命中后，下一次投篮检定+1（可叠加，最多+3）；
    /// 投篮打铁则层数清零。
    /// </summary>
    public class StreakShooterBuff : IBuff
    {
        public const int MaxStacks = 3;

        private readonly Player _player;
        private int _stacks;
        public int? StackCount => _stacks;
        private Action<bool>? _onShot;
        private StreakModifier? _modifier;

        public StreakShooterBuff(Player player)
        {
            _player = player;
        }

        public void Attach(Player player)
        {
            if (_modifier != null) return;
            _modifier = new StreakModifier(this);
            player.shooting.AddModifier(_modifier);

            _onShot = made =>
            {
                _stacks = made ? Math.Min(MaxStacks, _stacks + 1) : 0;
                if (made)
                    Console.WriteLine($"{player.name} is heating up (+{_stacks} next shot)");
                else if (_stacks == 0)
                    Console.WriteLine($"{player.name}'s streak is gone");
            };
            player.OnShotResolved.Attach(_onShot);
        }

        public void Detach(Player player)
        {
            if (_modifier == null) return;
            player.shooting.RemoveModifier(_modifier);
            _modifier = null;
            if (_onShot != null)
            {
                player.OnShotResolved.Detach(_onShot);
                _onShot = null;
            }
            _stacks = 0;
        }

        private class StreakModifier : AttributeModifier<int>
        {
            private readonly StreakShooterBuff _buff;

            public StreakModifier(StreakShooterBuff buff)
                : base("Streak shooter: +1 per made shot (max +3)", 0)
            {
                _buff = buff;
            }

            public override int GetValue(string message)
            {
                return message == ShootSkill.PhaseShotRoll ? _buff._stacks : 0;
            }
        }
    }
}
