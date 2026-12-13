using System;
using System.Collections.Generic;
using System.Linq;

namespace BoardGame
{
    /// <summary>
    /// 泛型属性类，用于存储数值
    /// </summary>
    /// <typeparam name="T">属性值的类型</typeparam>
    public class Attribute<T> where T : struct, IComparable, IFormattable, IConvertible
    {
        private T _baseValue;
        private List<AttributeModifier<T>> _modifiers = new();

        public T Value
        {
            get => _baseValue;
            set => _baseValue = value;
        }

        public Attribute(T value)
        {
            _baseValue = value;
        }

        public Attribute()
        {
            _baseValue = default;
        }

        public void AddModifier(AttributeModifier<T> modifier) => _modifiers.Add(modifier);
        public void RemoveModifier(AttributeModifier<T> modifier) => _modifiers.Remove(modifier);

        public T GetModifiedValue()
        {
            dynamic result = _baseValue;
            foreach (var modifier in _modifiers)
            {
                result += (dynamic)modifier.GetValue();
            }
            return result;
        }

        /// <summary>
        /// 带上下文信息的求值：将 message 传给每个修饰器，
        /// 由修饰器自行决定是否对该上下文生效（见 ContextualAttributeModifier）。
        /// 普通修饰器忽略 message，行为与 GetModifiedValue() 一致。
        /// </summary>
        public T GetModifiedValue(string message)
        {
            dynamic result = _baseValue;
            foreach (var modifier in _modifiers)
            {
                result += (dynamic)modifier.GetValue(message);
            }
            return result;
        }

        public void ClearModifiers() => _modifiers.Clear();
        public IReadOnlyList<AttributeModifier<T>> GetModifiers() => _modifiers;
    }

    public class AttributeModifier<T>
    {
        public string info;
        public T value;

        public AttributeModifier(string info, T value)
        {
            this.info = info;
            this.value = value;
        }

        public AttributeModifier(T value)
        {
            this.value = value;
            this.info = "";
        }

        public virtual T GetValue()
        {
            return value;
        }

        /// <summary>
        /// 带上下文信息的求值。基类实现忽略 message，
        /// ContextualAttributeModifier 等衍生类型可重载此方法来按上下文决定数值。
        /// </summary>
        public virtual T GetValue(string message)
        {
            return GetValue();
        }

        public override string ToString()
        {
            return $"{GetValue()}: {info}";
        }
    }
}
