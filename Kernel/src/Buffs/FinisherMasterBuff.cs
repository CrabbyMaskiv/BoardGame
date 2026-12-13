namespace BoardGame.Buffs
{
    /// <summary>
    /// 终结大师（规则书5.6 LeBron·突破手·被动）：距篮筐5英尺内，投篮能力+2。
    /// </summary>
    public class FinisherMasterBuff : FinisherBuff
    {
        public FinisherMasterBuff(Player player) : base(player, 2)
        {
        }
    }
}
