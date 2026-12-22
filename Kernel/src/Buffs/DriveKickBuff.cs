namespace BoardGame.Buffs
{
    /// <summary>
    /// 突破分球（规则书5.6 LeBron·突破手·被动）：距篮筐10英尺内，传球时控球能力+1。
    /// </summary>
    public class DriveKickBuff : IBuff
    {
        public const float Range = 10f;

        private DriveKickModifier? _modifier;

        public int ActiveCount => (_modifier?.GetValue() ?? 0) != 0 ? 1 : 0;

        public void Attach(Player player)
        {
            if (_modifier != null) return;
            _modifier = new DriveKickModifier(player, "Drive kick: handling +1 within 10 ft while passing", 1);
            player.handling.AddModifier(_modifier);
        }

        public void Detach(Player player)
        {
            if (_modifier == null) return;
            player.handling.RemoveModifier(_modifier);
            _modifier = null;
        }

        private class DriveKickModifier : ConditionalAttributeModifier<int>
        {
            private readonly Player _player;

            public DriveKickModifier(Player player, string info, int value)
                : base(info, value)
            {
                _player = player;
            }

            protected override bool Condition()
            {
                if (!_player.isPassing) return false;
                var basket = MatchManager.Instance.GetBasketPosition(_player.side);
                return Vector.Distance(_player.transform.position, basket) <= Range;
            }
        }
    }
}
