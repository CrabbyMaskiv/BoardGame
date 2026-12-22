namespace BoardGame.Buffs
{
    /// <summary>
    /// 大心脏（规则书5.9 JR Smith·被动）：投篮者附近（≤3英尺）有至少一名防守球员时，投篮检定+1。
    /// </summary>
    public class BigHeartBuff : IBuff
    {
        public const float DefenderRange = 3f;

        private BigHeartModifier? _modifier;

        public int ActiveCount => (_modifier?.GetValue(ShootSkill.PhaseShotRoll) ?? 0) != 0 ? 1 : 0;

        public void Attach(Player player)
        {
            if (_modifier != null) return;
            _modifier = new BigHeartModifier(player, "Big heart: shooting +1 with nearby defender", 1);
            player.shooting.AddModifier(_modifier);
        }

        public void Detach(Player player)
        {
            if (_modifier == null) return;
            player.shooting.RemoveModifier(_modifier);
            _modifier = null;
        }

        private class BigHeartModifier : AttributeModifier<int>
        {
            private readonly Player _player;

            public BigHeartModifier(Player player, string info, int value)
                : base(info, value)
            {
                _player = player;
            }

            public override int GetValue(string message)
            {
                if (message != ShootSkill.PhaseShotRoll) return 0;
                foreach (var opponent in MatchManager.Instance.GetOpponents(_player))
                {
                    if (opponent != null
                        && Vector.Distance(opponent.transform.position, _player.transform.position) <= DefenderRange)
                        return value;
                }
                return 0;
            }
        }
    }
}
