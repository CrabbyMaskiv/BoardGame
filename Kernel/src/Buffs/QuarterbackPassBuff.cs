namespace BoardGame.Buffs
{
    /// <summary>
    /// 四分卫长传（规则书5.8 Love·组织者·被动）：进行长度大于25英尺的传球时控球属性+2。
    /// </summary>
    public class QuarterbackPassBuff : IBuff
    {
        public const float LongPassDistance = 25f;

        private QuarterbackPassModifier? _modifier;

        public int ActiveCount => (_modifier?.GetValue() ?? 0) != 0 ? 1 : 0;

        public void Attach(Player player)
        {
            if (_modifier != null) return;
            _modifier = new QuarterbackPassModifier(player, $"Quarterback pass: handling +2 beyond {LongPassDistance} ft", 2);
            player.handling.AddModifier(_modifier);
        }

        public void Detach(Player player)
        {
            if (_modifier == null) return;
            player.handling.RemoveModifier(_modifier);
            _modifier = null;
        }

        private class QuarterbackPassModifier : ConditionalAttributeModifier<int>
        {
            private readonly Player _player;

            public QuarterbackPassModifier(Player player, string info, int value)
                : base(info, value)
            {
                _player = player;
            }

            protected override bool Condition()
            {
                if (!_player.isPassing) return false;
                var target = _player.Pass.target;
                if (target?.transform == null) return false;
                return Vector.Distance(_player.transform.position, target.transform.position) > LongPassDistance;
            }
        }
    }
}
