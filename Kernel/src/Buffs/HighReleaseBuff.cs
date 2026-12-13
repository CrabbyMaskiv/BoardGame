using System.Collections.Generic;

namespace BoardGame.Buffs
{
    /// <summary>
    /// 高出手点（规则书5.4 Durant·射手·被动）：判定投篮是否被封盖的拼点中摸高属性+2。
    /// 用上下文修饰器实现：仅在 ShootSkill.PhaseBlockContest（封盖拼点）阶段生效。
    /// </summary>
    public class HighReleaseBuff : IBuff
    {
        private ContextualAttributeModifier<int>? _modifier;

        public void Attach(Player player)
        {
            if (_modifier != null) return;
            _modifier = new ContextualAttributeModifier<int>("High release: vertical +2 vs block", 0);
            _modifier.SetContextValue(ShootSkill.PhaseBlockContest, 2);
            player.vertical.AddModifier(_modifier);
        }

        public void Detach(Player player)
        {
            if (_modifier == null) return;
            player.vertical.RemoveModifier(_modifier);
            _modifier = null;
        }
    }
}
