namespace BoardGame.Buffs
{
    /// <summary>
    /// 换对位行动力-1。两种来源：
    /// 防守智商（规则书5.3/5.5·被动，永久挂载）；
    /// 防守指挥（规则书5.3，限时1回合由DefensiveCommandSkill挂载）。
    /// </summary>
    public class MatchupDiscountBuff : IBuff
    {
        private AttributeModifier<float>? _modifier;

        public void Attach(Player player)
        {
            if (_modifier != null) return;
            _modifier = new AttributeModifier<float>("Matchup switch cost -1", -1f);
            player.Matchup.MobilityCost.AddModifier(_modifier);
        }

        public void Detach(Player player)
        {
            if (_modifier == null) return;
            player.Matchup.MobilityCost.RemoveModifier(_modifier);
            _modifier = null;
        }
    }
}
