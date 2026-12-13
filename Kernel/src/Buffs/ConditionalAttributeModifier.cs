using System;

namespace BoardGame.Buffs
{
    public class ConditionalAttributeModifier<T> : AttributeModifier<T>
        where T : struct, IComparable, IFormattable, IConvertible
    {
        public ConditionalAttributeModifier(string info, T value)
            : base(info, value)
        {
        }

        public ConditionalAttributeModifier(T value)
            : base(value)
        {
        }

        /// <summary>
        /// 判断是否满足条件，满足条件时返回修正值，不满足时返回默认值（0）。
        /// 子类可以重载此方法实现自定义条件逻辑。
        /// </summary>
        /// <returns>如果条件满足返回true</returns>
        protected virtual bool Condition()
        {
            return true;
        }

        public override T GetValue()
        {
            if (Condition())
            {
                return value;
            }
            return default;
        }
    }
}
