namespace BoardGame.Buffs
{
    /// <summary>
    /// 对抗终结（规则书5.6 LeBron·突破手·被动）：
    /// 距篮筐5英尺内且拥有加速标记时，在判断是否被封盖的拼点中
    /// 摸高获得等同于对抗属性的修正值。
    /// </summary>
    public class PhysicalFinishBuff : IBuff
    {
        public const float Range = 5f;

        private PhysicalFinishModifier? _modifier;

        public int ActiveCount => (_modifier?.GetValue(ShootSkill.PhaseBlockContest) ?? 0) != 0 ? 1 : 0;

        public void Attach(Player player)
        {
            if (_modifier != null) return;
            _modifier = new PhysicalFinishModifier(player);
            player.vertical.AddModifier(_modifier);
        }

        public void Detach(Player player)
        {
            if (_modifier == null) return;
            player.vertical.RemoveModifier(_modifier);
            _modifier = null;
        }

        private class PhysicalFinishModifier : AttributeModifier<int>
        {
            private readonly Player _player;

            public PhysicalFinishModifier(Player player)
                : base("Physical finish: vertical += physicality", 0)
            {
                _player = player;
            }

            public override int GetValue(string message)
            {
                if (message != ShootSkill.PhaseBlockContest) return 0;
                if (_player.speedUpMarker == null) return 0;
                var basket = MatchManager.Instance.GetBasketPosition(_player.side);
                if (Vector.Distance(_player.transform.position, basket) > Range) return 0;
                return _player.physicality.GetModifiedValue();
            }
        }
    }
}
