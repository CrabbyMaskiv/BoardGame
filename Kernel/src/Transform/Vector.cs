using System;

namespace BoardGame;

public struct Vector
{
    public float x;
    public float y;

    public Vector(float x, float y)
    {
        this.x = x;
        this.y = y;
    }

    public static Vector operator +(Vector a, Vector b) => new Vector(a.x + b.x, a.y + b.y);
    public static Vector operator -(Vector a, Vector b) => new Vector(a.x - b.x, a.y - b.y);
    public static Vector operator *(Vector v, float scalar) => new Vector(v.x * scalar, v.y * scalar);
    public static Vector operator *(float scalar, Vector v) => new Vector(v.x * scalar, v.y * scalar);
    public static Vector operator /(Vector v, float scalar) => new Vector(v.x / scalar, v.y / scalar);

    public float SqrMagnitude => x * x + y * y;
    public float Magnitude => MathF.Sqrt(SqrMagnitude);

    public static float Distance(Vector a, Vector b)
    {
        float dx = a.x - b.x;
        float dy = a.y - b.y;
        return MathF.Sqrt(dx * dx + dy * dy);
    }

    public static float Dot(Vector a, Vector b) => a.x * b.x + a.y * b.y;

    public static Vector FromAngle(float angle) => new Vector(MathF.Cos(angle), MathF.Sin(angle));

    public override string ToString() => $"({x}, {y})";
}
