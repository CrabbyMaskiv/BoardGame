
using System;

namespace BoardGame
{
    public class Transform
    {
        public Vector position;
        public Vector forward { get; private set; }
        public Vector right { get; private set; }

        public float x => position.x;
        public float y => position.y;

        private float _angle;
        public float angle
        {
            get => _angle;
            set
            {
                _angle = value;
                forward = Vector.FromAngle(value);
                right = Vector.FromAngle(value - MathF.PI / 2);
            }
        }
        public Transform()
        {
            angle = 0;
            position = new Vector(0, 0);
        }

        public Transform(Vector position, float angle)
        {
            this.angle = angle;
            this.position = position;
        }

        public Transform(float x, float y, float angle)
        {
            this.angle = angle;
            position = new Vector(x, y);
        }

        public Transform(Transform other)
        {
            angle = other.angle;
            this.position = other.position;
        }

        public Transform Move(float dist, float r = 0)
        {
            Transform result = new Transform(this);
            float angle = this.angle;

            if (r == 0)
            {
                result.position += Vector.FromAngle(angle) * dist;
            }
            else
            {
                float R = 1f / r;
                float theta = dist * r;
                float newAngle = angle + theta;

                float dx = R * (MathF.Sin(newAngle) - MathF.Sin(angle));
                float dy = -R * (MathF.Cos(newAngle) - MathF.Cos(angle));
                result.position += new Vector(dx, dy);
                result.angle = newAngle;
            
            }

            return result;
        }
    }

}
