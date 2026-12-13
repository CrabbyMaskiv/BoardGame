using System;

namespace BoardGame.Buffs
{
    /// <summary>
    /// 背身模式（规则书5.6 LeBron）：控球属性+2，无法获得加速标记；
    /// 传球或者投篮后自动取消（监听OnPassResolved/OnShotResolved）。
    /// 由PostUpModeSkill开启，不由config直接挂载。
    /// </summary>
    public class PostUpModeBuff : IBuff
    {
        private AttributeModifier<int>? _handlingMod;
        private Action? _onPass;
        private Action<bool>? _onShot;

        public void Attach(Player player)
        {
            if (_handlingMod != null) return;
            _handlingMod = new AttributeModifier<int>("Post-up mode: handling +2", 2);
            player.handling.AddModifier(_handlingMod);

            _onPass = () => player.RemoveBuff(this);
            _onShot = (bool _) => player.RemoveBuff(this);
            player.OnPassResolved.Attach(_onPass);
            player.OnShotResolved.Attach(_onShot);
        }

        public void Detach(Player player)
        {
            if (_handlingMod == null) return;
            player.handling.RemoveModifier(_handlingMod);
            _handlingMod = null;

            if (_onPass != null)
            {
                player.OnPassResolved.Detach(_onPass);
                _onPass = null;
            }
            if (_onShot != null)
            {
                player.OnShotResolved.Detach(_onShot);
                _onShot = null;
            }
        }
    }
}
