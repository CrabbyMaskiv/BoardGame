namespace BoardGame.Buffs
{
    /// <summary>
    /// 冒险抢断状态（规则书5.3 Draymond·防守重心）：开启时，
    /// 传球路线经过附近的防守者与传球者进行横移 vs 控球拼点：
    /// 大成功=抢断；普通成功=球被拨出界；失败=自己获得3失衡。
    /// 由GambleStealSkill在防守回合开启，回合结束自动关闭。
    /// </summary>
    public class GambleStealBuff : IBuff
    {
        public bool Enabled { get; set; }

        public int ActiveCount => Enabled ? 1 : 0;

        public void Attach(Player player) { }
        public void Detach(Player player) { }
    }
}
