namespace BoardGame.Buffs;

/// <summary>小打大减益：横移-1，限时1回合（规则书5.1 Curry·小打大，由SmallBigSkill拼点成功后挂载到防守者）。</summary>
public class SmallBigDebuffBuff : IBuff
{
    private readonly AttributeModifier<int> _lateralModifier = new AttributeModifier<int>("Small-big debuff", -1);

    public void Attach(Player player) => player.lateral.AddModifier(_lateralModifier);

    public void Detach(Player player) => player.lateral.RemoveModifier(_lateralModifier);
}
