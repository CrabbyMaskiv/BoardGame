namespace BoardGame.Buffs
{
    /// <summary>
    /// 强硬掩护者（规则书5.3 Draymond·掩护人·被动）：掩护成功阻挡对手时给予对方2点失衡。
    /// 本身无修饰器，作为标记由MoveSkill在ScreenCollider拼点成功时读取。
    /// </summary>
    public class HardScreenBuff : IBuff
    {
        public void Attach(Player player) { }
        public void Detach(Player player) { }
    }
}
