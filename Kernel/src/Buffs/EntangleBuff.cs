using System;
using System.Collections.Generic;

namespace BoardGame.Buffs
{
    /// <summary>
    /// 缠绕（规则书5.2/5.5 领防箭头）：目标球员的加速/变向/急停行动力消耗-1，
    /// 持续到下次攻防转换（ possession change 时通过 onStartOffense/onStartDefense 触发器自动移除）。
    /// </summary>
    public class EntangleBuff : IBuff
    {
        private readonly List<AttributeModifier<float>> _modifiers = new();
        private Player? _target;
        private Action? _onPossessionChange;

        public void Activate(Player target)
        {
            if (_target == target) return;
            if (_target != null)
                _target.RemoveBuff(this);
            target.AddBuff(this); // 注册到目标球员的中央buff管理并Attach
            _target = target;

            // 下次攻防转换：SetOffenseSide会向新进攻方发onStartOffense、向新防守方发onStartDefense，
            // 每名球员恰好触发其中一个
            _onPossessionChange = () => { if (_target != null) _target.RemoveBuff(this); };
            target.onStartOffense.Attach(_onPossessionChange);
            target.onStartDefense.Attach(_onPossessionChange);
        }

        public void Attach(Player player)
        {
            if (_modifiers.Count > 0) return;
            AddCostModifier(player.Accelerate.MobilityCost);
            AddCostModifier(player.ChangeDirection.MobilityCost);
            AddCostModifier(player.Stop.MobilityCost);
        }

        private void AddCostModifier(Attribute<float> cost)
        {
            var mod = new AttributeModifier<float>("Entangle: speed move cost -1", -1f);
            cost.AddModifier(mod);
            _modifiers.Add(mod);
        }

        public void Detach(Player player)
        {
            player.Accelerate.MobilityCost.RemoveModifier(_modifiers[0]);
            player.ChangeDirection.MobilityCost.RemoveModifier(_modifiers[1]);
            player.Stop.MobilityCost.RemoveModifier(_modifiers[2]);
            _modifiers.Clear();

            if (_onPossessionChange != null)
            {
                player.onStartOffense.Detach(_onPossessionChange);
                player.onStartDefense.Detach(_onPossessionChange);
                _onPossessionChange = null;
            }
            _target = null;
        }
    }
}
