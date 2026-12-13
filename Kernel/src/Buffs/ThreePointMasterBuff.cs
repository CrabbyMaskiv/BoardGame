namespace BoardGame.Buffs
{
    /// <summary>
    /// 三分大师（规则书5.1 Curry·射手·被动）：在三分线外投篮能力+2。
    /// </summary>
    public class ThreePointMasterBuff : ThreePointerBuff
    {
        public ThreePointMasterBuff(Player player) : base(player, 2)
        {
        }
    }
}
