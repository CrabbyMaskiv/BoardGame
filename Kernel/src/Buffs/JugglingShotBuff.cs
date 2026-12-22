namespace BoardGame.Buffs
{
    /// <summary>
    /// 杂耍投篮（规则书5.7 Kyrie·被动）：拥有加速标记不影响投篮时的投篮属性。
    /// 实现为：有加速标记时抵消快攻标记自带的-2投篮命中惩罚。
    /// </summary>
    public class JugglingShotBuff : IBuff
    {
        private JugglingShotModifier? _modifier;

        public int ActiveCount => (_modifier?.GetValue(ShootSkill.PhaseShotRoll) ?? 0) != 0 ? 1 : 0;

        public void Attach(Player player)
        {
            if (_modifier != null) return;
            _modifier = new JugglingShotModifier(player);
            player.shooting.AddModifier(_modifier);
        }

        public void Detach(Player player)
        {
            if (_modifier == null) return;
            player.shooting.RemoveModifier(_modifier);
            _modifier = null;
        }

        private class JugglingShotModifier : AttributeModifier<int>
        {
            private readonly Player _player;

            public JugglingShotModifier(Player player)
                : base("Juggling shot: ignores speed-up shot penalty", 0)
            {
                _player = player;
            }

            public override int GetValue(string message)
            {
                if (message == ShootSkill.PhaseShotRoll && _player.speedUpMarker != null)
                    return 2; // 抵消加速标记的-2命中惩罚
                return 0;
            }
        }
    }
}
