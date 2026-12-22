using System;

namespace BoardGame.Buffs
{
    /// <summary>
    /// 吃饼（规则书5.10 Tristan Thompson·内线终结者·被动）：
    /// 在距篮筐5英尺内接到传球后、运球之前，投篮属性+3。
    /// 监听OnCatch挂载条件修饰器，OnStartDribble（开始运球）时移除。
    /// </summary>
    public class AlleyOopFinishBuff : IBuff
    {
        public const float Range = 5f;

        private Action? _onCatch;
        private Action? _onDribble;
        private RangeLimitedModifier? _modifier;

        public int ActiveCount => (_modifier?.GetValue() ?? 0) != 0 ? 1 : 0;

        public void Attach(Player player)
        {
            if (_onCatch != null) return;

            _onCatch = () =>
            {
                if (_modifier != null) return;
                _modifier = new RangeLimitedModifier(
                    player, "Alley-oop finish: shooting +3 within 5 ft after catch", 3);
                player.shooting.AddModifier(_modifier);
                Console.WriteLine($"{player.name} is ready to finish at the rim (+3 shooting before dribble)");
            };
            _onDribble = () =>
            {
                if (_modifier == null) return;
                player.shooting.RemoveModifier(_modifier);
                _modifier = null;
            };

            player.OnCatch.Attach(_onCatch);
            player.OnStartDribble.Attach(_onDribble);
        }

        public void Detach(Player player)
        {
            if (_onCatch != null)
            {
                player.OnCatch.Detach(_onCatch);
                player.OnStartDribble.Detach(_onDribble);
                _onCatch = null;
                _onDribble = null;
            }
            if (_modifier != null)
            {
                player.shooting.RemoveModifier(_modifier);
                _modifier = null;
            }
        }

        /// <summary>接球生效、运球失效的距离限制修饰器。</summary>
        private class RangeLimitedModifier : AttributeModifier<int>
        {
            private readonly Player _player;

            public RangeLimitedModifier(Player player, string info, int value)
                : base(info, value)
            {
                _player = player;
            }

            public override int GetValue()
            {
                var basket = MatchManager.Instance.GetBasketPosition(_player.side);
                if (Vector.Distance(_player.transform.position, basket) <= Range)
                    return value;
                return 0;
            }
        }
    }
}
