namespace BoardGame.Buffs
{
    /// <summary>
    /// 封盖大师（规则书5.3 Draymond·护筐手·被动）：封盖时摸高属性+2。
    /// 条件：球员处于封盖状态（isBlocking）期间生效。
    /// </summary>
    public class BlockMasterBuff : IBuff
    {
        private BlockMasterModifier? _modifier;

        public int ActiveCount => (_modifier?.GetValue() ?? 0) != 0 ? 1 : 0;

        public void Attach(Player player)
        {
            if (_modifier != null) return;
            _modifier = new BlockMasterModifier(player, "Block master: vertical +2", 2);
            player.vertical.AddModifier(_modifier);
        }

        public void Detach(Player player)
        {
            if (_modifier == null) return;
            player.vertical.RemoveModifier(_modifier);
            _modifier = null;
        }

        private class BlockMasterModifier : ConditionalAttributeModifier<int>
        {
            private readonly Player _player;

            public BlockMasterModifier(Player player, string info, int value)
                : base(info, value)
            {
                _player = player;
            }

            protected override bool Condition()
            {
                return _player.isBlocking;
            }
        }
    }
}
