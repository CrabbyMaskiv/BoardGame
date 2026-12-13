namespace BoardGame.Buffs
{
    /// <summary>
    /// 对抗性防守（规则书5.5 Iguodala·被动）：盯防持球者获得普通成功时，持球者获得1点失衡。
    /// 本身无修饰器，作为标记由MoveSkill在DefendCollider普通成功时读取。
    /// </summary>
    public class PhysicalDefenseBuff : IBuff
    {
        public void Attach(Player player) { }
        public void Detach(Player player) { }
    }
}
