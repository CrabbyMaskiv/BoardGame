namespace BoardGame.Buffs
{
    public class ReduceShootCostBuff : IBuff
    {
        private AttributeModifier<float>? _modifier;

        public void Attach(Player player)
        {
            if (_modifier != null) return;
            _modifier = new AttributeModifier<float>("Shoot cost reduction", -1f);
            player.Shoot.MobilityCost.AddModifier(_modifier);
        }

        public void Detach(Player player)
        {
            if (_modifier == null) return;
            player.Shoot.MobilityCost.RemoveModifier(_modifier);
            _modifier = null;
        }
    }
}
