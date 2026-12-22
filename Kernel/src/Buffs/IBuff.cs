namespace BoardGame.Buffs
{
    public interface IBuff
    {
        /// <summary>当前层数；无层数机制的 Buff 返回 null。</summary>
        int? StackCount => null;

        // Contextual effects report eligibility for their own contest.
        int ActiveCount => StackCount ?? 1;

        void Attach(Player player);
        void Detach(Player player);
    }
}
