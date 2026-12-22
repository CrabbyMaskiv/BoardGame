namespace BoardGame.Buffs
{
    /// <summary>
    /// 中距离大师（规则书5.4 Durant·射手·被动）：距篮筐10英尺到三分线之间投篮能力+2。
    /// </summary>
    public class MidRangeBuff : IBuff
    {
        private MidRangeModifier? _modifier;

        public int ActiveCount => (_modifier?.GetValue() ?? 0) != 0 ? 1 : 0;

        public void Attach(Player player)
        {
            if (_modifier != null) return;
            _modifier = new MidRangeModifier(player, "Mid-range master: shooting +2", 2);
            player.shooting.AddModifier(_modifier);
        }

        public void Detach(Player player)
        {
            if (_modifier == null) return;
            player.shooting.RemoveModifier(_modifier);
            _modifier = null;
        }

        private class MidRangeModifier : ConditionalAttributeModifier<int>
        {
            private const float InnerRange = 10f;
            private readonly Player _player;

            public MidRangeModifier(Player player, string info, int value)
                : base(info, value)
            {
                _player = player;
            }

            protected override bool Condition()
            {
                var basket = MatchManager.Instance.GetBasketPosition(_player.side);
                float distance = Vector.Distance(_player.transform.position, basket);
                return distance > InnerRange && distance <= MatchManager.ThreePointDistance;
            }
        }
    }
}
