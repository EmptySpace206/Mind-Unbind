using System;
using CocosSharp;

namespace MindMove.Cocos
{
    // Layer configuration shared by all layered GlitterDots
    public static class GlitterDotLayers
    {
        const int DefaultLayerCount = 9;

        // Combined alpha shared between the layers (60 per layer with 9 layers)
        const int TotalAlpha = 540;

        // Fraction of the dot radius used by each layer, largest first
        public static float[] RadiusFactors { get; private set; } = CreateRadiusFactors(DefaultLayerCount);

        // Per-layer alpha, higher when there are fewer layers
        public static byte Alpha => (byte)Math.Min(byte.MaxValue, TotalAlpha / RadiusFactors.Length);

        public static void Init(int layerCount)
        {
            RadiusFactors = CreateRadiusFactors(layerCount);
        }

        static float[] CreateRadiusFactors(int layerCount)
        {
            if (layerCount < 1)
            {
                throw new ArgumentOutOfRangeException(nameof(layerCount), layerCount, "At least one layer is required.");
            }

            float[] factors = new float[layerCount];
            for (int i = 0; i < layerCount; i++)
            {
                factors[i] = (float)(layerCount - i) / layerCount;
            }

            return factors;
        }
    }

    public class GlitterDot : IDisposable
    {
        DrawNode node;
        bool mDisposed;

        readonly DrawPoint pt;
        readonly DrawPoint? travelPt;
        readonly DrawColor color;
        float radius;

        long startDrawTicks;
        long endDrawTicks;
        long duration;
        long lastUpdate = 0;

        float radiusMult = 1;

        readonly double MinColorMult = 0.667;
        readonly double MaxColorMult = 1.333;

        readonly bool layered;

        readonly CCLayer layer;

        public GlitterDot(ref CCLayer _layer, DrawPoint _pt, DrawColor _color, float _radius, double minColorMult = 0, double maxColorMult = 0, bool _layered = false, DrawPoint? _travelPt = null)
        {
            pt = _pt;
            travelPt = _travelPt;
            color = _color;
            radius = _radius;

            if (minColorMult > 0 && maxColorMult > 0)
            {
                MinColorMult = minColorMult;
                MaxColorMult = maxColorMult;
            }

            layered = _layered;

            if (layered)
            {
                // We do this because we get extra brightness with layering
                MinColorMult *= 0.86f;
                MaxColorMult *= 0.86f;
                radius *= 1.12f;
            }

            layer = _layer;

            node = new DrawNode();
            node.IsOpacityCascaded = true;
            node.IsColorModifiedByOpacity = true;
        }

        public void Dispose()
        {
            if (mDisposed) { return; }
            Clear();
            mDisposed = true;
            GC.SuppressFinalize(this);
        }

        public void Clear()
        {
            if (node != null)
            {
                node.Clear();
                node.Dispose();
                layer.RemoveChild(node);
                node = null;
            }
        }

        public void SetStartEndDrawTicks(long _startDrawTicks, long _endDrawTicks)
        {
            startDrawTicks = _startDrawTicks;
            endDrawTicks = _endDrawTicks;
            duration = endDrawTicks - startDrawTicks;
        }

        public void SetRadiusMultiplier(double mult)
        {
            radiusMult = (float)mult;
        }

        public void ReAddToLayer()
        {
            if (node != null)
            {
                if (node.Parent != layer)
                {
                    layer.AddChild(node);
                }
                node.Visible = true;
            }
        }

        public void SetTerminateIfDrawNotStarted()
        {
            if (lastUpdate == 0)
            {
                endDrawTicks = startDrawTicks = lastUpdate = DateTime.UtcNow.Ticks;
            }
        }

        // Returns true when hidden after being shown, indicating this GlitterDot is no longer needed
        public bool ShowOrHide()
        {
            return ShowOrHide(DateTime.UtcNow.Ticks);
        }

        // Pass a shared frame timestamp when updating many dots so their animation phases
        // are consistent and the caller only needs to query the clock once.
        public bool ShowOrHide(long now)
        {
            bool retval = false;

            if (node != null)
            {
                if (now > endDrawTicks)
                {
                    Clear();
                    retval = true;
                }
                else if (now > startDrawTicks)
                {
                    if (lastUpdate == 0)
                    {
                        DrawColor minColor = ThemeColors.AdjustColorsForMultipler(MinColorMult, color.R, color.G, color.B);
                        if (layered)
                        {
                            // Slightly reduce additive intensity.
                            minColor.A = GlitterDotLayers.Alpha;
                        }
                        node.DrawSolidCircle(pt, radius * radiusMult * (float)MinColorMult, minColor, layered ? CCBlendMode.Additive : CCBlendMode.Alpha);
                        if (node.Parent != layer)
                        {
                            layer.AddChild(node);
                        }
                        lastUpdate = now;
                    }
                    else if (now - lastUpdate > SharedParams.PulsatePeriod * TimeSpan.TicksPerMillisecond)
                    {
                        // Brighten or darken the dot. Brighten it until half the duration, then darken it
                        double colorMult;
                        double percentDuration = (double)(now - startDrawTicks) / duration;
                        if (percentDuration < 0.5)
                        {
                            colorMult = ((percentDuration * 2) * (MaxColorMult - MinColorMult)) + MinColorMult;
                        }
                        else
                        {
                            colorMult = MaxColorMult - ((percentDuration - 0.5) * 2 * (MaxColorMult - MinColorMult));
                        }

                        DrawColor adjColor = ThemeColors.AdjustColorsForMultipler(colorMult, color.R, color.G, color.B);

                        node.Clear();
                        node.Visible = false;

                        DrawPoint pt1 = pt;
                        if (travelPt != null)
                        {
                            float t = (float)percentDuration;
                            pt1 = new DrawPoint(
                                ((1 - t) * pt.X) + (t * travelPt.Value.X),
                                ((1 - t) * pt.Y) + (t * travelPt.Value.Y));
                        }

                        if (layered)
                        {
                            // We set an alpha and draw multiple dots to get a layered brightness effect.
                            // Further reduce additive intensity to avoid over-whitening at the core.
                            adjColor.A = GlitterDotLayers.Alpha;
                            float baseRadius = radius * radiusMult * (float)colorMult;
                            float[] radiusFactors = GlitterDotLayers.RadiusFactors;
                            for (int i = 0; i < radiusFactors.Length; i++)
                            {
                                node.DrawSolidCircle(pt1, baseRadius * radiusFactors[i], adjColor, CCBlendMode.Additive);
                            }
                        }
                        else
                        {
                            node.DrawSolidCircle(pt1, radius * radiusMult * (float)colorMult, adjColor, CCBlendMode.Alpha);
                        }

                        node.Visible = true;
                        lastUpdate = now;
                    }
                }
            }
            else
            {
                // Shouldn't be needed, but for safty so the caller can respond to being finished
                retval = true;
            }

            return retval;
        }
    }
}