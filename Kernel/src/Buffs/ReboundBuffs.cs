namespace BoardGame.Buffs
{
    /// <summary>
    /// 后场篮板精英（规则书5.8 Love·篮板手·被动）：拼抢后场篮板时摸高能力+1。
    /// 通过 MatchManager.PhaseRebound 阶段标识识别篮板拼点。
    /// </summary>
    public class DefensiveReboundBuff : ReboundBuffBase
    {
        public DefensiveReboundBuff(Player player) : base(player, 1, offensive: false, "Defensive rebound: vertical +1")
        {
        }
    }

    /// <summary>
    /// 前场篮板大师（规则书5.10 Tristan Thompson·篮板手·被动）：拼抢前场篮板时摸高能力+2。
    /// </summary>
    public class OffensiveReboundBuff : ReboundBuffBase
    {
        public OffensiveReboundBuff(Player player) : base(player, 2, offensive: true, "Offensive rebound: vertical +2")
        {
        }
    }

    /// <summary>篮板类被动的公共基类：仅在篮板拼点阶段、且攻防身份匹配时生效。</summary>
    public abstract class ReboundBuffBase : IBuff
    {
        private readonly int _bonus;
        private readonly bool _offensive;
        private readonly string _info;
        private ReboundModifier? _modifier;

        protected ReboundBuffBase(Player player, int bonus, bool offensive, string info)
        {
            _bonus = bonus;
            _offensive = offensive;
            _info = info;
        }

        public int ActiveCount => (_modifier?.GetValue(MatchManager.PhaseRebound) ?? 0) != 0 ? 1 : 0;

        public void Attach(Player player)
        {
            if (_modifier != null) return;
            _modifier = new ReboundModifier(player, _info, _bonus, _offensive);
            player.vertical.AddModifier(_modifier);
        }

        public void Detach(Player player)
        {
            if (_modifier == null) return;
            player.vertical.RemoveModifier(_modifier);
            _modifier = null;
        }

        private class ReboundModifier : AttributeModifier<int>
        {
            private readonly Player _player;
            private readonly int _bonus;
            private readonly bool _offensive;

            public ReboundModifier(Player player, string info, int bonus, bool offensive)
                : base(info, 0)
            {
                _player = player;
                _bonus = bonus;
                _offensive = offensive;
            }

            public override int GetValue(string message)
            {
                if (message != MatchManager.PhaseRebound) return 0;
                bool isOffense = _player.side == MatchManager.Instance.currentOffenseSide;
                return isOffense == _offensive ? _bonus : 0;
            }
        }
    }
}
