using System;
using System.Collections.Generic;

namespace BoardGame.Buffs
{
    /// <summary>
    /// 上下文修饰器：调用方在求值时通过 message 传入上下文信息，
    /// 修饰器根据 message 自行决定本次生效的数值。
    /// 未注册该 message 时返回默认修正值 value（通常为 0，即不生效）。
    /// </summary>
    public class ContextualAttributeModifier<T> : AttributeModifier<T>
        where T : struct, IComparable, IFormattable, IConvertible
    {
        private readonly Dictionary<string, T> _contextValues = new();

        public ContextualAttributeModifier(string info, T value)
            : base(info, value)
        {
        }

        public ContextualAttributeModifier(T value)
            : base(value)
        {
        }

        /// <summary>注册某个 message 上下文下应生效的数值。</summary>
        public void SetContextValue(string message, T contextValue)
        {
            _contextValues[message] = contextValue;
        }

        /// <summary>根据调用方传入的 message 决定最终数值。</summary>
        public override T GetValue(string message)
        {
            if (message != null && _contextValues.TryGetValue(message, out var contextValue))
            {
                return contextValue;
            }
            return value;
        }
    }
}
