namespace BoardGame.Buffs
{
    /// <summary>
    /// 三分线外加成（射手系被动）。bonus 默认+1（三分精英），Curry 三分大师为+2。
    /// </summary>
    public class ThreePointerBuff : IBuff
    {
        private readonly int _bonus;
        private ThreePointShootingModifier? _modifier;

        public ThreePointerBuff(Player player, int bonus = 1)
        {
            _bonus = bonus;
        }

        public int ActiveCount => (_modifier?.GetValue() ?? 0) != 0 ? 1 : 0;

        public void Attach(Player player)
        {
            if (_modifier != null) return;
            _modifier = new ThreePointShootingModifier(player, $"Three-point bonus +{_bonus}", _bonus);
            player.shooting.AddModifier(_modifier);
        }

        public void Detach(Player player)
        {
            if (_modifier == null) return;
            player.shooting.RemoveModifier(_modifier);
            _modifier = null;
        }

        private class ThreePointShootingModifier : ConditionalAttributeModifier<int>
        {
            private readonly Player _player;

            public ThreePointShootingModifier(Player player, string info, int value)
                : base(info, value)
            {
                _player = player;
            }

            protected override bool Condition()
            {
                return MatchManager.Instance.IsBeyondThreePointLine(_player);
            }
        }
    }
}
