namespace BoardGame.Buffs
{
    /// <summary>
    /// 口袋传球的接球加成（规则书5.1）：接球人下一回合投篮能力+1。
    /// 由PocketPassSkill在传球成功且满足三分线内外条件时挂载为限时buff。
    /// </summary>
    public class PocketPassCatchBuff : IBuff
    {
        private AttributeModifier<int>? _modifier;

        public void Attach(Player player)
        {
            if (_modifier != null) return;
            _modifier = new AttributeModifier<int>("Pocket pass catch bonus", 1);
            player.shooting.AddModifier(_modifier);
        }

        public void Detach(Player player)
        {
            if (_modifier == null) return;
            player.shooting.RemoveModifier(_modifier);
            _modifier = null;
        }
    }
}
