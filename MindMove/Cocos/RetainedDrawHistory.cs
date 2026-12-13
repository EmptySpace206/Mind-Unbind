using System;
using System.Collections.Generic;
using CocosSharp;
using SkiaSharp;

namespace MindMove.Cocos
{
    /// <summary>
    /// Retains one sample per move instead of rebuilding drawing commands whenever
    /// history compresses. X positions are move indices mapped to screen space at render
    /// time; strokes and round caps therefore keep their screen-space thickness.
    /// </summary>
    sealed class RetainedDrawHistory : CCNode
    {
        readonly struct Sample
        {
            public readonly double Angle;
            public readonly DrawColor BandColor;
            public readonly DrawColor LineColor;

            public Sample(ScoredDraw draw)
            {
                Angle = draw.relativeAngleAvg;
                BandColor = draw.color;
                LineColor = draw.secondaryColor;
            }
        }

        // Shared only by this UI-thread renderer, with no native allocations per frame.
        static readonly SKPaint paint = new SKPaint { IsAntialias = true, BlendMode = SKBlendMode.SrcOver };
        readonly List<Sample> samples = new List<Sample>();
        List<ScoredDraw> source;
        ScoredDraw lastRetainedMove;
        int sourceStart;
        float startX, endX, minY, maxY, xIncrement, innerWidth;
        DrawColor backgroundColor, borderColor;
        SKBitmap cachedGraph;
        SKCanvas cachedCanvas;
        bool cacheDirty = true;
        float cachedHeight, cacheLeft, cacheTop;
        byte cachedOpacity;

        public void SetHistory(List<ScoredDraw> history, int start, int end,
            float graphStartX, float graphEndX, float graphMinY, float graphMaxY,
            float step, float lineWidth, DrawColor background, DrawColor border)
        {
            start = Math.Clamp(start, 0, history.Count);
            end = Math.Clamp(end, start, history.Count);
            int count = end - start;

            // Continuity replaces/slices history, and replay can rewind. Those operations
            // invalidate the retained prefix; ordinary drawing only appends to it.
            bool reset = !ReferenceEquals(source, history) || sourceStart != start ||
                count < samples.Count ||
                (samples.Count > 0 && !ReferenceEquals(lastRetainedMove, history[start + samples.Count - 1]));
            cacheDirty |= reset || count != samples.Count ||
                startX != graphStartX || endX != graphEndX ||
                minY != graphMinY || maxY != graphMaxY ||
                xIncrement != step || innerWidth != lineWidth ||
                !SameColor(backgroundColor, background) || !SameColor(borderColor, border);
            if (reset) { samples.Clear(); }

            source = history;
            sourceStart = start;
            for (int i = samples.Count; i < count; i++)
            {
                samples.Add(new Sample(history[start + i]));
            }
            lastRetainedMove = count > 0 ? history[end - 1] : null;

            // Changing the graph range/scale does not require rebuilding any samples.
            startX = graphStartX;
            endX = graphEndX;
            minY = graphMinY;
            maxY = graphMaxY;
            xIncrement = step;
            innerWidth = lineWidth;
            backgroundColor = background;
            borderColor = border;
        }

        static SKColor ToColor(DrawColor color, byte opacity) =>
            new SKColor(color.R, color.G, color.B, (byte)(color.A * (opacity / 255f)));

        static bool SameColor(DrawColor first, DrawColor second) =>
            first.R == second.R && first.G == second.G && first.B == second.B && first.A == second.A;

        protected override void RenderSelf(SKCanvas canvas, float height)
        {
            if (cacheDirty || cachedGraph == null || cachedHeight != height || cachedOpacity != Opacity)
            {
                RebuildCache(height);
            }

            canvas.DrawBitmap(cachedGraph, cacheLeft, cacheTop);
        }

        void RebuildCache(float height)
        {
            float left = Math.Min(startX, Math.Min(endX, startX + samples.Count * xIncrement));
            float right = Math.Max(startX, Math.Max(endX, startX + samples.Count * xIncrement));
            float bottom = Math.Min(minY, maxY);
            float top = Math.Max(minY, maxY);
            for (int i = 0; i < samples.Count; i++)
            {
                float y = (float)(minY + (maxY - minY) * (1 - samples[i].Angle));
                bottom = Math.Min(bottom, y);
                top = Math.Max(top, y);
            }

            // Include round caps and antialiasing, and keep the original pixel phase.
            float padding = Math.Max(1, Math.Abs(innerWidth) * 1.667f) + 2;
            cacheLeft = MathF.Floor(left - padding);
            cacheTop = MathF.Floor(height - top - padding);
            int width = Math.Max(1, (int)MathF.Ceiling(right + padding - cacheLeft));
            int bitmapHeight = Math.Max(1, (int)MathF.Ceiling(height - bottom + padding - cacheTop));
            if (cachedGraph == null || cachedGraph.Width != width || cachedGraph.Height != bitmapHeight)
            {
                cachedCanvas?.Dispose();
                cachedGraph?.Dispose();
                cachedGraph = new SKBitmap(new SKImageInfo(width, bitmapHeight,
                    SKColorType.Rgba8888, SKAlphaType.Premul));
                cachedCanvas = new SKCanvas(cachedGraph);
            }

            cachedCanvas.Clear(SKColors.Transparent);
            cachedCanvas.Save();
            cachedCanvas.Translate(-cacheLeft, -cacheTop);
            DrawHistory(cachedCanvas, height);
            cachedCanvas.Restore();
            cachedHeight = height;
            cachedOpacity = Opacity;
            cacheDirty = false;
        }

        public override void Dispose()
        {
            cachedCanvas?.Dispose();
            cachedCanvas = null;
            cachedGraph?.Dispose();
            cachedGraph = null;
            cacheDirty = true;
            base.Dispose();
        }

        void DrawHistory(SKCanvas canvas, float height)
        {
            // Match CCDrawNode's current width convention (argument is half the stroke).
            paint.Style = SKPaintStyle.Stroke;
            paint.StrokeCap = SKStrokeCap.Butt;
            paint.StrokeWidth = 2;
            paint.Color = ToColor(borderColor, Opacity);
            canvas.DrawLine(startX, height - maxY, endX, height - maxY, paint);
            canvas.DrawLine(startX, height - minY, endX, height - minY, paint);

            float range = maxY - minY;
            float middle = minY + range * 0.5f;
            float lastY = middle;
            var background = ToColor(backgroundColor, Opacity);
            for (int i = 0; i < samples.Count; i++)
            {
                Sample sample = samples[i];
                float x1 = startX + i * xIncrement;
                float x2 = startX + (i + 1) * xIncrement;
                float y = (float)(minY + range * (1 - sample.Angle));

                // Preserve the original ordering: each band followed by its dark underlay,
                // then all colored waveform segments in a second pass above the bands.
                paint.StrokeCap = SKStrokeCap.Butt;
                paint.StrokeWidth = range;
                paint.Color = ToColor(sample.BandColor, Opacity);
                canvas.DrawLine(x1, height - middle, x2, height - middle, paint);

                paint.StrokeCap = SKStrokeCap.Round;
                paint.StrokeWidth = innerWidth * 1.667f * 2;
                paint.Color = background;
                canvas.DrawLine(x1, height - lastY, x2, height - y, paint);
                lastY = y;
            }

            lastY = middle;
            paint.StrokeCap = SKStrokeCap.Round;
            paint.StrokeWidth = innerWidth * 2;
            for (int i = 0; i < samples.Count; i++)
            {
                Sample sample = samples[i];
                float y = (float)(minY + range * (1 - sample.Angle));
                paint.Color = ToColor(sample.LineColor, Opacity);
                canvas.DrawLine(startX + i * xIncrement, height - lastY,
                    startX + (i + 1) * xIncrement, height - y, paint);
                lastY = y;
            }
        }
    }
}
