using System;

namespace BoardGame.Buffs
{
    public class CatchAndShootBuff : IBuff
    {
        private readonly AttributeModifier<float> _shootCostModifier = new("Catch & shoot bonus", -1f);
        private Player? _attachedPlayer;
        private Action? _onCatchListener;
        private Action? _onStartDribbleListener;
        private bool _modifierActive;

        public int ActiveCount => _modifierActive ? 1 : 0;

        public void Attach(Player player)
        {
            if (_attachedPlayer != null) return;
            _attachedPlayer = player;

            _onCatchListener = () => ApplyModifier();
            _onStartDribbleListener = () => RemoveModifier();

            player.OnCatch.Attach(_onCatchListener);
            player.OnStartDribble.Attach(_onStartDribbleListener);

            // 如果玩家当前已经有球，立即生效（支持中途Attach）
            if (player.hasBall)
            {
                ApplyModifier();
            }
        }

        public void Detach(Player player)
        {
            if (_attachedPlayer == null || _attachedPlayer != player) return;

            RemoveModifier();

            if (_onCatchListener != null)
                player.OnCatch.Detach(_onCatchListener);
            if (_onStartDribbleListener != null)
                player.OnStartDribble.Detach(_onStartDribbleListener);

            _attachedPlayer = null;
            _onCatchListener = null;
            _onStartDribbleListener = null;
        }

        private void ApplyModifier()
        {
            if (_modifierActive || _attachedPlayer == null) return;
            _attachedPlayer.Shoot.MobilityCost.AddModifier(_shootCostModifier);
            _modifierActive = true;
        }

        private void RemoveModifier()
        {
            if (!_modifierActive || _attachedPlayer == null) return;
            _attachedPlayer.Shoot.MobilityCost.RemoveModifier(_shootCostModifier);
            _modifierActive = false;
        }
    }
}
