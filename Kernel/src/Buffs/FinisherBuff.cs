namespace BoardGame.Buffs
{
    /// <summary>
    /// 距篮筐5英尺内投篮加成。bonus默认+1（终结精英，Iguodala），
    /// 终结大师（LeBron）为+2，见 <see cref="FinisherMasterBuff"/>。
    /// </summary>
    public class FinisherBuff : IBuff
    {
        public const float Range = 5f;

        private readonly int _bonus;
        private FinisherModifier? _modifier;

        public FinisherBuff(Player player, int bonus = 1)
        {
            _bonus = bonus;
        }

        public int ActiveCount => (_modifier?.GetValue() ?? 0) != 0 ? 1 : 0;

        public void Attach(Player player)
        {
            if (_modifier != null) return;
            _modifier = new FinisherModifier(player, $"Finisher: shooting +{_bonus} within 5 ft", _bonus);
            player.shooting.AddModifier(_modifier);
        }

        public void Detach(Player player)
        {
            if (_modifier == null) return;
            player.shooting.RemoveModifier(_modifier);
            _modifier = null;
        }

        private class FinisherModifier : ConditionalAttributeModifier<int>
        {
            private readonly Player _player;

            public FinisherModifier(Player player, string info, int value)
                : base(info, value)
            {
                _player = player;
            }

            protected override bool Condition()
            {
                var basket = MatchManager.Instance.GetBasketPosition(_player.side);
                return Vector.Distance(_player.transform.position, basket) <= Range;
            }
        }
    }
}
