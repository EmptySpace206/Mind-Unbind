using System;
using System.Collections.Generic;
using Android.Content;
using Android.Graphics;
using Android.Runtime;
using Android.Util;
using Android.Views;
using SkiaSharp;
using SkiaSharp.Views.Android;

namespace CocosSharp
{
    public enum CCLineCap
    {
        Butt,
        Round
    }

    public enum CCTextAlignment
    {
        Left,
        Center,
        Right
    }

    public enum CCLabelFormat
    {
        SystemFont
    }

    public enum CCBlendMode
    {
        Alpha,
        Additive
    }

    public struct CCSize
    {
        public float Width;
        public float Height;

        public CCSize(float width, float height)
        {
            Width = width;
            Height = height;
        }

        public CCPoint Center => new CCPoint(Width / 2f, Height / 2f);
    }

    public struct CCSizeI
    {
        public int Width;
        public int Height;

        public CCSizeI(int width, int height)
        {
            Width = width;
            Height = height;
        }
    }

    public struct CCPoint
    {
        public float X;
        public float Y;

        public CCPoint(float x, float y)
        {
            X = x;
            Y = y;
        }
    }

    public struct CCRect
    {
        public float MinX;
        public float MinY;
        public float Width;
        public float Height;

        public CCRect(float x, float y, float width, float height)
        {
            MinX = x;
            MinY = y;
            Width = width;
            Height = height;
        }

        public float MaxX => MinX + Width;
        public float MaxY => MinY + Height;
        public float MidX => MinX + (Width / 2f);
        public float MidY => MinY + (Height / 2f);
        public CCPoint Center => new CCPoint(MidX, MidY);
        public CCSize Size => new CCSize(Width, Height);

        public bool ContainsPoint(CCPoint p)
        {
            return p.X >= MinX && p.X <= MaxX && p.Y >= MinY && p.Y <= MaxY;
        }
    }

    public struct CCColor3B
    {
        public byte R;
        public byte G;
        public byte B;

        public CCColor3B(byte r, byte g, byte b)
        {
            R = r;
            G = g;
            B = b;
        }

        public CCColor3B(CCColor4B c)
        {
            R = c.R;
            G = c.G;
            B = c.B;
        }

        public static implicit operator CCColor4B(CCColor3B c) => new CCColor4B(c.R, c.G, c.B, 255);
    }

    public struct CCColor4B
    {
        public byte R;
        public byte G;
        public byte B;
        public byte A;

        public CCColor4B(byte r, byte g, byte b, byte a)
        {
            R = r;
            G = g;
            B = b;
            A = a;
        }

        public static implicit operator CCColor3B(CCColor4B c) => new CCColor3B(c.R, c.G, c.B);
    }

    public class CCTouch
    {
        public int Id { get; set; }
        public CCPoint Location { get; set; }
    }

    public class CCEvent
    {
        public void StopPropogation()
        {
        }
    }

    public class CCEventListenerTouchAllAtOnce
    {
        public Action<List<CCTouch>, CCEvent> OnTouchesBegan { get; set; }
        public Action<List<CCTouch>, CCEvent> OnTouchesMoved { get; set; }
        public Action<List<CCTouch>, CCEvent> OnTouchesEnded { get; set; }
        public Action<List<CCTouch>, CCEvent> OnTouchesCancelled { get; set; }
    }

    internal interface ICCRenderable
    {
        void Render(SKCanvas canvas, float height);
    }

    public class CCNode : ICCRenderable
    {
        private readonly List<CCNode> _children = new();
        private readonly Dictionary<CCNode, long> _childInsertOrder = new();
        private static long _nextInsertOrder = 0;
        private bool _childrenSortDirty = false;

        public bool Visible { get; set; } = true;
        public bool IsOpacityCascaded { get; set; }
        public bool IsColorModifiedByOpacity { get; set; }
        public float PositionX { get; set; }
        public float PositionY { get; set; }
        public CCPoint Position
        {
            get => new CCPoint(PositionX, PositionY);
            set
            {
                PositionX = value.X;
                PositionY = value.Y;
            }
        }

        private int _zOrder;
        public int ZOrder
        {
            get => _zOrder;
            set
            {
                if (_zOrder == value)
                {
                    return;
                }

                _zOrder = value;
                Parent?.MarkChildrenSortDirty();
            }
        }
        public byte Opacity { get; set; } = 255;
        public CCNode Parent { get; internal set; }
        public virtual CCRect BoundingRect => new CCRect(PositionX, PositionY, 0, 0);
        public virtual CCRect BoundingBox => BoundingRect;

        public int ChildrenCount => _children.Count;

        public void AddChild(CCNode child)
        {
            if (child == null) return;

            if (ReferenceEquals(child.Parent, this) && _children.Contains(child))
            {
                return;
            }

            if (child.Parent != null && !ReferenceEquals(child.Parent, this))
            {
                child.Parent.RemoveChild(child);
            }

            child.Parent = this;
            _childInsertOrder[child] = ++_nextInsertOrder;
            if (_childrenSortDirty)
            {
                // A ZOrder change is pending; render will sort the batch once.
                _children.Add(child);
            }
            else
            {
                // Insert after existing siblings with the same ZOrder. The new child
                // has the newest insertion ID, so this preserves stable draw ordering
                // without sorting the entire growing stroke history on every addition.
                int low = 0;
                int high = _children.Count;
                while (low < high)
                {
                    int middle = low + (high - low) / 2;
                    if (_children[middle].ZOrder <= child.ZOrder)
                    {
                        low = middle + 1;
                    }
                    else
                    {
                        high = middle;
                    }
                }
                _children.Insert(low, child);
            }
        }

        public void AddChild(CCNode child, int zOrder)
        {
            if (child == null) return;
            child.ZOrder = zOrder;
            AddChild(child);
        }

        public void RemoveChild(CCNode child)
        {
            if (child == null) return;
            if (_children.Remove(child))
            {
                _childInsertOrder.Remove(child);
                child.Parent = null;
                // Removing a child cannot change the relative order of its siblings.
                // Preserve any pending sort, but do not schedule one just for removal.
            }
        }

        public void RemoveAllChildren()
        {
            foreach (var child in _children)
            {
                child.Parent = null;
            }

            _children.Clear();
            _childInsertOrder.Clear();
            _childrenSortDirty = false;
        }

        public virtual void Cleanup()
        {
        }

        public virtual void Dispose()
        {
        }

        protected virtual void RenderSelf(SKCanvas canvas, float height)
        {
        }

        public virtual void Render(SKCanvas canvas, float height)
        {
            if (!Visible) return;

            if (_childrenSortDirty)
            {
                SortChildren();
                _childrenSortDirty = false;
            }

            RenderSelf(canvas, height);
            // Rendering and input run on the UI thread. Keep tree mutations in update/input
            // callbacks, not RenderSelf: index iteration avoids allocations but is not a snapshot.
            for (int i = 0; i < _children.Count; i++)
            {
                var child = _children[i];
                child.Render(canvas, height);
            }
        }

        internal IEnumerable<CCNode> GetChildren() => _children;

        internal void MarkChildrenSortDirty()
        {
            _childrenSortDirty = true;
        }

        private void SortChildren()
        {
            _children.Sort((a, b) =>
            {
                var zCmp = a.ZOrder.CompareTo(b.ZOrder);
                if (zCmp != 0)
                {
                    return zCmp;
                }

                var aOrder = _childInsertOrder.TryGetValue(a, out var ao) ? ao : 0;
                var bOrder = _childInsertOrder.TryGetValue(b, out var bo) ? bo : 0;
                return aOrder.CompareTo(bOrder);
            });
        }
    }

    public class CCLayer : CCNode
    {
        private readonly List<CCEventListenerTouchAllAtOnce> _touchListeners = new();
        private readonly CCTouch _singleTouch = new CCTouch();
        private readonly List<CCTouch> _singleTouchList;

        public CCSize ContentSize { get; internal set; }
        public override CCRect BoundingRect => new CCRect(0, 0, ContentSize.Width, ContentSize.Height);
        public override CCRect BoundingBox => BoundingRect;

        public CCLayer()
        {
            _singleTouchList = new List<CCTouch>(1) { _singleTouch };
        }

        public void AddEventListener(CCEventListenerTouchAllAtOnce listener)
        {
            if (listener != null)
            {
                _touchListeners.Add(listener);
            }
        }

        internal void DispatchTouch(MotionEvent e, float scaleX, float scaleY, float surfaceHeight)
        {
            if (_touchListeners.Count == 0) return;

            var touchX = e.GetX(e.ActionIndex) * scaleX;
            var touchY = e.GetY(e.ActionIndex) * scaleY;

            _singleTouch.Id = e.GetPointerId(e.ActionIndex);
            _singleTouch.Location = new CCPoint(touchX, surfaceHeight - touchY);

            var evt = new CCEvent();
            foreach (var listener in _touchListeners)
            {
                switch (e.ActionMasked)
                {
                    case MotionEventActions.Down:
                    case MotionEventActions.PointerDown:
                        listener.OnTouchesBegan?.Invoke(_singleTouchList, evt);
                        break;
                    case MotionEventActions.Move:
                        listener.OnTouchesMoved?.Invoke(_singleTouchList, evt);
                        break;
                    case MotionEventActions.Up:
                    case MotionEventActions.PointerUp:
                        listener.OnTouchesEnded?.Invoke(_singleTouchList, evt);
                        break;
                    case MotionEventActions.Cancel:
                        listener.OnTouchesCancelled?.Invoke(_singleTouchList, evt);
                        break;
                }
            }
        }
    }

    internal abstract class CCPrimitive
    {
        public abstract void Draw(SKCanvas canvas, float height, byte opacity);
        public abstract CCRect Bounds { get; }

        protected static float ToSkiaY(float y, float height) => height - y;
        protected static SKColor ToColor(CCColor4B color, byte opacity)
        {
            var alpha = (byte)(color.A * (opacity / 255f));
            return new SKColor(color.R, color.G, color.B, alpha);
        }
    }

    internal sealed class CCLinePrimitive : CCPrimitive
    {
        private static readonly SKPaint s_linePaint = new SKPaint();

        private CCPoint _from;
        private CCPoint _to;
        private float _width;
        private CCColor4B _color;
        private CCLineCap _lineCap;

        public CCLinePrimitive(CCPoint from, CCPoint to, float width, CCColor4B color, CCLineCap lineCap)
        {
            Update(from, to, width, color, lineCap);
        }

        public void Update(CCPoint from, CCPoint to, float width, CCColor4B color, CCLineCap lineCap)
        {
            _from = from;
            _to = to;
            _width = width;
            _color = color;
            _lineCap = lineCap;
        }

        public override void Draw(SKCanvas canvas, float height, byte opacity)
        {
            s_linePaint.Color = ToColor(_color, opacity);
            s_linePaint.Style = SKPaintStyle.Stroke;
            // CocosSharp line width behavior is effectively diameter-like for many
            // call sites in this project, so map to Skia stroke width by doubling.
            s_linePaint.StrokeWidth = _width * 2f;
            s_linePaint.IsAntialias = true;
            s_linePaint.StrokeCap = _lineCap == CCLineCap.Round ? SKStrokeCap.Round : SKStrokeCap.Butt;

            canvas.DrawLine(_from.X, ToSkiaY(_from.Y, height), _to.X, ToSkiaY(_to.Y, height), s_linePaint);
        }

        public override CCRect Bounds
        {
            get
            {
                var minX = Math.Min(_from.X, _to.X);
                var minY = Math.Min(_from.Y, _to.Y);
                var maxX = Math.Max(_from.X, _to.X);
                var maxY = Math.Max(_from.Y, _to.Y);
                return new CCRect(minX, minY, maxX - minX, maxY - minY);
            }
        }
    }

    internal sealed class CCCirclePrimitive : CCPrimitive
    {
        private static readonly SKPaint s_circlePaint = new SKPaint();

        private CCPoint _center;
        private float _radius;
        private CCColor4B _color;
        private bool _filled;
        private CCBlendMode _blendMode;

        public CCCirclePrimitive(CCPoint center, float radius, CCColor4B color, bool filled, CCBlendMode blendMode)
        {
            Update(center, radius, color, filled, blendMode);
        }

        public void Update(CCPoint center, float radius, CCColor4B color, bool filled, CCBlendMode blendMode)
        {
            _center = center;
            _radius = radius;
            _color = color;
            _filled = filled;
            _blendMode = blendMode;
        }

        public override void Draw(SKCanvas canvas, float height, byte opacity)
        {
            s_circlePaint.Color = ToColor(_color, opacity);
            s_circlePaint.IsAntialias = true;
            s_circlePaint.Style = _filled ? SKPaintStyle.Fill : SKPaintStyle.Stroke;
            s_circlePaint.StrokeWidth = 1f;
            s_circlePaint.BlendMode = _blendMode == CCBlendMode.Additive ? SKBlendMode.Plus : SKBlendMode.SrcOver;

            canvas.DrawCircle(_center.X, ToSkiaY(_center.Y, height), _radius, s_circlePaint);
        }

        public override CCRect Bounds => new CCRect(_center.X - _radius, _center.Y - _radius, _radius * 2f, _radius * 2f);
    }

    internal sealed class CCRectPrimitive : CCPrimitive
    {
        private static readonly SKPaint s_rectPaint = new SKPaint();

        private CCRect _rect;
        private CCColor4B _color;

        public CCRectPrimitive(CCRect rect, CCColor4B color)
        {
            Update(rect, color);
        }

        public void Update(CCRect rect, CCColor4B color)
        {
            _rect = rect;
            _color = color;
        }

        public override void Draw(SKCanvas canvas, float height, byte opacity)
        {
            s_rectPaint.Color = ToColor(_color, opacity);
            s_rectPaint.IsAntialias = false;
            s_rectPaint.Style = SKPaintStyle.Fill;

            var skRect = new SKRect(
                _rect.MinX,
                ToSkiaY(_rect.MaxY, height),
                _rect.MaxX,
                ToSkiaY(_rect.MinY, height));

            canvas.DrawRect(skRect, s_rectPaint);
        }

        public override CCRect Bounds => _rect;
    }

    public class CCDrawNode : CCNode
    {
        private readonly List<CCPrimitive> _primitives = new();
        private int _activePrimitiveCount;
        private SKPicture _cachedPicture;
        private bool _pictureDirty = true;
        private float _cachedHeight;
        private byte _cachedOpacity;

        void InvalidatePicture()
        {
            _pictureDirty = true;
        }

        public void DrawLine(CCPoint from, CCPoint to, float lineWidth, CCColor4B color, CCLineCap lineCap = CCLineCap.Butt)
        {
            CCLinePrimitive primitive;
            if (_activePrimitiveCount < _primitives.Count && _primitives[_activePrimitiveCount] is CCLinePrimitive existing)
            {
                primitive = existing;
                primitive.Update(from, to, lineWidth, color, lineCap);
            }
            else
            {
                primitive = new CCLinePrimitive(from, to, lineWidth, color, lineCap);
                if (_activePrimitiveCount < _primitives.Count)
                {
                    _primitives[_activePrimitiveCount] = primitive;
                }
                else
                {
                    _primitives.Add(primitive);
                }
            }

            _activePrimitiveCount++;
            InvalidatePicture();
        }

        public void DrawCircle(CCPoint center, float radius, CCColor4B color)
        {
            CCCirclePrimitive primitive;
            if (_activePrimitiveCount < _primitives.Count && _primitives[_activePrimitiveCount] is CCCirclePrimitive existing)
            {
                primitive = existing;
                primitive.Update(center, radius, color, false, CCBlendMode.Alpha);
            }
            else
            {
                primitive = new CCCirclePrimitive(center, radius, color, false, CCBlendMode.Alpha);
                if (_activePrimitiveCount < _primitives.Count)
                {
                    _primitives[_activePrimitiveCount] = primitive;
                }
                else
                {
                    _primitives.Add(primitive);
                }
            }

            _activePrimitiveCount++;
            InvalidatePicture();
        }

        public void DrawSolidCircle(CCPoint center, float radius, CCColor4B color, CCBlendMode blendMode = CCBlendMode.Alpha)
        {
            CCCirclePrimitive primitive;
            if (_activePrimitiveCount < _primitives.Count && _primitives[_activePrimitiveCount] is CCCirclePrimitive existing)
            {
                primitive = existing;
                primitive.Update(center, radius, color, true, blendMode);
            }
            else
            {
                primitive = new CCCirclePrimitive(center, radius, color, true, blendMode);
                if (_activePrimitiveCount < _primitives.Count)
                {
                    _primitives[_activePrimitiveCount] = primitive;
                }
                else
                {
                    _primitives.Add(primitive);
                }
            }

            _activePrimitiveCount++;
            InvalidatePicture();
        }

        public void DrawSolidRect(CCRect rect, CCColor4B color)
        {
            CCRectPrimitive primitive;
            if (_activePrimitiveCount < _primitives.Count && _primitives[_activePrimitiveCount] is CCRectPrimitive existing)
            {
                primitive = existing;
                primitive.Update(rect, color);
            }
            else
            {
                primitive = new CCRectPrimitive(rect, color);
                if (_activePrimitiveCount < _primitives.Count)
                {
                    _primitives[_activePrimitiveCount] = primitive;
                }
                else
                {
                    _primitives.Add(primitive);
                }
            }

            _activePrimitiveCount++;
            InvalidatePicture();
        }

        public void Clear()
        {
            // Retain command storage for the next redraw. Only the active prefix is rendered
            // or included in bounds; unused commands are reused rather than allocated each frame.
            _activePrimitiveCount = 0;
            InvalidatePicture();
        }

        public override CCRect BoundingRect
        {
            get
            {
                if (_activePrimitiveCount == 0)
                {
                    return new CCRect(PositionX, PositionY, 0, 0);
                }

                float minX = float.MaxValue;
                float minY = float.MaxValue;
                float maxX = float.MinValue;
                float maxY = float.MinValue;

                for (int i = 0; i < _activePrimitiveCount; i++)
                {
                    var primitive = _primitives[i];
                    var b = primitive.Bounds;
                    minX = Math.Min(minX, b.MinX);
                    minY = Math.Min(minY, b.MinY);
                    maxX = Math.Max(maxX, b.MaxX);
                    maxY = Math.Max(maxY, b.MaxY);
                }

                return new CCRect(minX, minY, maxX - minX, maxY - minY);
            }
        }

        protected override void RenderSelf(SKCanvas canvas, float height)
        {
            if (_pictureDirty || _cachedPicture == null || _cachedHeight != height || _cachedOpacity != Opacity)
            {
                _cachedPicture?.Dispose();
                _cachedPicture = null;

                if (_activePrimitiveCount > 0)
                {
                    using var recorder = new SKPictureRecorder();
                    SKCanvas recordingCanvas = recorder.BeginRecording(new SKRect(-100000, -100000, 100000, 100000));
                    for (int i = 0; i < _activePrimitiveCount; i++)
                    {
                        _primitives[i].Draw(recordingCanvas, height, Opacity);
                    }
                    _cachedPicture = recorder.EndRecording();
                }

                _cachedHeight = height;
                _cachedOpacity = Opacity;
                _pictureDirty = false;
            }

            if (_cachedPicture != null)
            {
                canvas.DrawPicture(_cachedPicture);
            }
        }

        public override void Dispose()
        {
            _cachedPicture?.Dispose();
            _cachedPicture = null;
            _primitives.Clear();
            _activePrimitiveCount = 0;
            base.Dispose();
        }
    }

    public class CCLabel : CCNode
    {
        public CCLabel(string text, string fontName, float fontSize, CCLabelFormat format)
        {
            Text = text;
            FontName = fontName;
            FontSize = fontSize;
        }

        public CCLabel(string text, string fontName, float fontSize)
            : this(text, fontName, fontSize, CCLabelFormat.SystemFont)
        {
        }

        public CCLabel(string text, string fontName, float fontSize, CCSize dimensions, CCLabelFormat format)
            : this(text, fontName, fontSize, format)
        {
            Dimensions = dimensions;
        }

        public CCLabel(string text, string fontName, float fontSize, CCSize dimensions)
            : this(text, fontName, fontSize, dimensions, CCLabelFormat.SystemFont)
        {
        }

        public string Text { get; set; }
        public string FontName { get; }
        public float FontSize { get; }
        public CCSize Dimensions { get; }
        public CCColor3B Color { get; set; } = new CCColor3B(255, 255, 255);
        public CCTextAlignment HorizontalAlignment { get; set; } = CCTextAlignment.Left;

        protected override void RenderSelf(SKCanvas canvas, float height)
        {
            using var paint = new SKPaint
            {
                Color = new SKColor(Color.R, Color.G, Color.B, Opacity),
                TextSize = FontSize,
                IsAntialias = true,
                Typeface = SKTypeface.FromFamilyName(FontName)
            };

            paint.TextAlign = HorizontalAlignment switch
            {
                CCTextAlignment.Center => SKTextAlign.Center,
                CCTextAlignment.Right => SKTextAlign.Right,
                _ => SKTextAlign.Left
            };

            if (string.IsNullOrEmpty(Text)) return;

            var lines = Text.Replace("\r", string.Empty).Split('\n');
            paint.GetFontMetrics(out var metrics);
            var lineHeight = (metrics.Descent - metrics.Ascent) + metrics.Leading;
            if (lineHeight <= 0)
            {
                lineHeight = FontSize * 1.15f;
            }

            // CocosSharp labels are centered around Position by default.
            var totalHeight = lineHeight * lines.Length;
            var yTop = (height - PositionY) - (totalHeight / 2f);
            var baseline = yTop - metrics.Ascent;

            for (var i = 0; i < lines.Length; i++)
            {
                canvas.DrawText(lines[i], PositionX, baseline + (i * lineHeight), paint);
            }
        }

        public override CCRect BoundingRect
        {
            get
            {
                var width = Math.Max(0f, (Text?.Length ?? 0) * FontSize * 0.5f);
                return new CCRect(PositionX - width / 2f, PositionY - FontSize, width, FontSize * 1.2f);
            }
        }
    }

    public class CCScene : CCNode
    {
        private readonly List<CCLayer> _layers = new();
        private bool _scheduleEnabled;

        public CCGameView GameView { get; }

        public CCScene(CCGameView gameView)
        {
            GameView = gameView;
        }

        public virtual void OnEnter()
        {
        }

        public virtual void OnEnterTransitionDidFinish()
        {
        }

        public virtual void OnExit()
        {
        }

        public virtual void Update(float dt)
        {
        }

        public void Schedule()
        {
            _scheduleEnabled = true;
        }

        internal bool IsScheduled() => _scheduleEnabled;

        public void AddLayer(CCLayer layer)
        {
            if (layer == null) return;

            layer.ContentSize = new CCSize(GameView.Width, GameView.Height);
            _layers.Add(layer);
            AddChild(layer);
        }

        public new void RemoveAllChildren()
        {
            base.RemoveAllChildren();
            _layers.Clear();
        }

        internal void SetLayerSizes(float width, float height)
        {
            foreach (var layer in _layers)
            {
                layer.ContentSize = new CCSize(width, height);
            }
        }

        internal void DispatchTouch(MotionEvent e, float scaleX, float scaleY, float surfaceHeight)
        {
            foreach (var layer in _layers)
            {
                layer.DispatchTouch(e, scaleX, scaleY, surfaceHeight);
            }
        }
    }

    public class CCTransitionCrossFade
    {
        public float Duration { get; }
        public CCScene Scene { get; }

        public CCTransitionCrossFade(float duration, CCScene scene)
        {
            Duration = duration;
            Scene = scene;
        }
    }

    public class CCDirector
    {
        private readonly Stack<CCScene> _sceneStack = new();
        private readonly CCGameView _view;

        public CCDirector(CCGameView view)
        {
            _view = view;
        }

        public void PushScene(CCTransitionCrossFade transition)
        {
            if (transition?.Scene == null) return;

            if (_sceneStack.Count > 0)
            {
                _sceneStack.Peek().OnExit();
            }

            _sceneStack.Push(transition.Scene);
            _view.SetCurrentScene(transition.Scene);
        }

        public void PopScene()
        {
            if (_sceneStack.Count == 0) return;

            var old = _sceneStack.Pop();
            old.OnExit();

            if (_sceneStack.Count > 0)
            {
                _view.SetCurrentScene(_sceneStack.Peek());
            }
        }

        internal void SetRootScene(CCScene scene)
        {
            _sceneStack.Clear();
            _sceneStack.Push(scene);
        }
    }

    [Register("CocosSharp.CCGameView")]
    public class CCGameView : SKCanvasView
    {
        private CCScene _currentScene;
        private long _lastTicks;
        private int _surfaceWidth;
        private int _surfaceHeight;

        public CCGameView(Context context) : base(context)
        {
            Init();
        }

        public CCGameView(Context context, IAttributeSet attrs) : base(context, attrs)
        {
            Init();
        }

        public CCGameView(IntPtr javaReference, JniHandleOwnership transfer) : base(javaReference, transfer)
        {
            Init();
        }

        public event EventHandler ViewCreated;

        public CCSizeI DesignResolution { get; set; }

        public CCDirector Director { get; private set; }

        private bool _viewCreatedRaised;

        private void Init()
        {
            Director = new CCDirector(this);
            PaintSurface += OnPaintSurface;
        }

        protected override void OnSizeChanged(int w, int h, int oldw, int oldh)
        {
            base.OnSizeChanged(w, h, oldw, oldh);

            if (!_viewCreatedRaised && w > 0 && h > 0)
            {
                _viewCreatedRaised = true;
                ViewCreated?.Invoke(this, EventArgs.Empty);
            }

            _currentScene?.SetLayerSizes(w, h);
            Invalidate();
        }

        public override bool OnTouchEvent(MotionEvent e)
        {
            var scaleX = (Width > 0 && _surfaceWidth > 0) ? (float)_surfaceWidth / Width : 1f;
            var scaleY = (Height > 0 && _surfaceHeight > 0) ? (float)_surfaceHeight / Height : 1f;
            var surfaceHeight = _surfaceHeight > 0 ? _surfaceHeight : Height;

            _currentScene?.DispatchTouch(e, scaleX, scaleY, surfaceHeight);
            return true;
        }

        public void RunWithScene(CCScene scene)
        {
            if (scene == null) return;

            Director.SetRootScene(scene);
            SetCurrentScene(scene);
        }

        internal void SetCurrentScene(CCScene scene)
        {
            _currentScene = scene;
            var width = _surfaceWidth > 0 ? _surfaceWidth : Width;
            var height = _surfaceHeight > 0 ? _surfaceHeight : Height;
            _currentScene.SetLayerSizes(width, height);
            _currentScene.OnEnter();
            _currentScene.OnEnterTransitionDidFinish();
            _lastTicks = DateTime.UtcNow.Ticks;
            Invalidate();
        }

        private void OnPaintSurface(object sender, SKPaintSurfaceEventArgs e)
        {
            var canvas = e.Surface.Canvas;
            canvas.Clear(SKColors.Transparent);

            if (_surfaceWidth != e.Info.Width || _surfaceHeight != e.Info.Height)
            {
                _surfaceWidth = e.Info.Width;
                _surfaceHeight = e.Info.Height;
                _currentScene?.SetLayerSizes(_surfaceWidth, _surfaceHeight);
            }

            if (_currentScene == null)
            {
                return;
            }

            var now = DateTime.UtcNow.Ticks;
            float dt = 0f;
            if (_lastTicks > 0)
            {
                dt = (now - _lastTicks) / (float)TimeSpan.TicksPerSecond;
            }
            _lastTicks = now;

            if (_currentScene.IsScheduled())
            {
                _currentScene.Update(dt);
            }

            _currentScene.Render(canvas, e.Info.Height);

            Invalidate();
        }
    }
}
