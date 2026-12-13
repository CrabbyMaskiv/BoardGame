namespace BoardGame.Buffs
{
    public interface IBuff
    {
        /// <summary>当前层数；无层数机制的 Buff 返回 null。</summary>
        int? StackCount => null;

        void Attach(Player player);
        void Detach(Player player);
    }
}
