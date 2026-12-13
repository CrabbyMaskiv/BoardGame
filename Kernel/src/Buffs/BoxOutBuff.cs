namespace BoardGame.Buffs
{
    /// <summary>
    /// 卡位精英（规则书5.10 Tristan Thompson·被动）：在抢位/卡位的对抗拼点中对抗能力+1。
    /// 通过 MatchManager.PhasePositionContest 阶段标识识别卡位拼点。
    /// </summary>
    public class BoxOutBuff : IBuff
    {
        private BoxOutModifier? _modifier;

        public void Attach(Player player)
        {
            if (_modifier != null) return;
            _modifier = new BoxOutModifier(player, "Box-out elite: physicality +1 in position contests", 1);
            player.physicality.AddModifier(_modifier);
        }

        public void Detach(Player player)
        {
            if (_modifier == null) return;
            player.physicality.RemoveModifier(_modifier);
            _modifier = null;
        }

        private class BoxOutModifier : AttributeModifier<int>
        {
            public BoxOutModifier(Player player, string info, int value)
                : base(info, value)
            {
            }

            public override int GetValue(string message)
            {
                return message == MatchManager.PhasePositionContest ? value : 0;
            }
        }
    }
}
