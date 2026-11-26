using Microsoft.Win32;
using System.Buffers;
using System.Diagnostics;
using System.Drawing;
using System.Drawing.Imaging;
using System.Runtime.InteropServices;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Shapes;
using System.Windows.Threading;
using WgcSharp;
using PixelFormat = System.Drawing.Imaging.PixelFormat;

namespace VirtualDesktopCaptureTest;

public partial class MainWindow : Window
{
    private readonly DispatcherTimer _timer;
    private CancellationTokenSource? _cts;
    private PendingFrame? _latest;
    private WriteableBitmap? _bitmap;
    private YoloDetector? _detector;
    private string? _modelPath;
    private readonly HashSet<int> _hidden = new();
    private readonly Stopwatch _clock = Stopwatch.StartNew();
    private long _captured, _changed, _errors, _inferred;
    private long _prevCaptured, _prevChanged, _prevInferred;
    private TimeSpan _prevTime;
    private bool _running;
    private string _error = "";

    public MainWindow()
    {
        InitializeComponent();
        _timer = new DispatcherTimer(DispatcherPriority.Render) { Interval = TimeSpan.FromMilliseconds(33) };
        _timer.Tick += PreviewTick;
        _timer.Start();
        Loaded += (_, _) => RefreshWindows();
        Closing += (_, _) => { _cts?.Cancel(); _timer.Stop(); Interlocked.Exchange(ref _latest, null)?.Dispose(); };
    }

    private void RefreshWindows()
    {
        var prior = (WindowsCombo.SelectedItem as WindowItem)?.Handle ?? 0;
        var windows = WindowFinder.ListWindows();
        WindowsCombo.ItemsSource = windows;
        WindowsCombo.SelectedItem = windows.FirstOrDefault(w => w.Handle == prior)
            ?? windows.FirstOrDefault(w => w.ProcessName.Contains("X-Plane", StringComparison.OrdinalIgnoreCase))
            ?? windows.FirstOrDefault();
    }
    private void RefreshButton_Click(object sender, RoutedEventArgs e) => RefreshWindows();

    private void ModelButton_Click(object sender, RoutedEventArgs e)
    {
        if (_running) { StatusText.Text = "Stop before changing models"; return; }
        var dialog = new OpenFileDialog { Filter = "ONNX models|*.onnx", Title = "Select YOLO26 detector" };
        if (dialog.ShowDialog(this) != true) return;
        try
        {
            var next = new YoloDetector(dialog.FileName);
            _detector?.Dispose();
            _detector = next;
            _modelPath = dialog.FileName;
            _hidden.Clear();
            BuildClassControls();
            ModelButton.Content = System.IO.Path.GetFileName(dialog.FileName);
            StatusText.Text = $"Loaded {next.InputWidth}×{next.InputHeight} ONNX";
        }
        catch (Exception ex) { StatusText.Text = "Model error: " + ex.Message; }
    }

    private void SettingsButton_Click(object sender, RoutedEventArgs e) => SettingsPopup.IsOpen = !SettingsPopup.IsOpen;
    private void BuildClassControls()
    {
        ClassesPanel.Children.Clear();
        if (_detector is null) return;
        if (_detector.Classes.Length == 0)
        {
            ClassesPanel.Children.Add(new TextBlock { Text = "No names in ONNX metadata; all classes visible." });
            return;
        }
        for (int i = 0; i < _detector.Classes.Length; i++)
        {
            int id = i;
            var check = new CheckBox { Content = $"{i}: {_detector.Classes[i]}", IsChecked = true, Margin = new Thickness(0, 2, 0, 2) };
            check.Checked += (_, _) => _hidden.Remove(id);
            check.Unchecked += (_, _) => _hidden.Add(id);
            ClassesPanel.Children.Add(check);
        }
    }

    private async void StartButton_Click(object sender, RoutedEventArgs e)
    {
        if (_running || WindowsCombo.SelectedItem is not WindowItem item) return;
        if (!WindowFinder.IsWindow(item.Handle)) { StatusText.Text = "Window closed; refresh"; return; }
        _running = true;
        _captured = _changed = _errors = _inferred = _prevCaptured = _prevChanged = _prevInferred = 0;
        _prevTime = TimeSpan.Zero; _clock.Restart(); _error = "";
        _cts = new CancellationTokenSource();
        SettingsPopup.IsOpen = false;
        StartButton.IsEnabled = false; StopButton.IsEnabled = true;
        ModelButton.IsEnabled = false; WindowsCombo.IsEnabled = false;
        try { await Task.Run(() => CaptureLoop(item.Handle, _cts.Token)); }
        catch (OperationCanceledException) { }
        catch (Exception ex) { _error = ex.Message; }
        finally
        {
            _running = false;
            StartButton.IsEnabled = true; StopButton.IsEnabled = false;
            ModelButton.IsEnabled = true; WindowsCombo.IsEnabled = true;
            _cts?.Dispose(); _cts = null;
            StatusText.Text = string.IsNullOrEmpty(_error) ? "Stopped" : "Stopped: " + _error;
        }
    }
    private void StopButton_Click(object sender, RoutedEventArgs e) => _cts?.Cancel();

    private async Task CaptureLoop(nint hwnd, CancellationToken token)
    {
        // WgcSharp creates a WGC session per screenshot. Target 15 FPS but never queue frames.
        const double intervalMs = 1000.0 / 15.0;
        var sw = Stopwatch.StartNew();
        double due = 0;
        ulong lastHash = 0;
        bool hashSet = false;
        while (!token.IsCancellationRequested)
        {
            if (!WindowFinder.IsWindow(hwnd)) { _error = "Target window closed"; return; }
            double delay = due - sw.Elapsed.TotalMilliseconds;
            if (delay > 1) await Task.Delay(TimeSpan.FromMilliseconds(delay), token).ConfigureAwait(false);
            due = Math.Max(due + intervalMs, sw.Elapsed.TotalMilliseconds);
            PendingFrame? frame = null;
            try
            {
                using var captured = WindowCapture.CaptureWindow(hwnd, CaptureStrategy.WgcOnly, timeoutMs: 850);
                if (captured is null) { Interlocked.Increment(ref _errors); continue; }
                var crop = ClientArea.GetCaptureCrop(hwnd, captured.Width, captured.Height);
                // Crop to CLIENT area first, then take its 1280x720 top-left region.
                crop.Width = Math.Min(crop.Width, 1280);
                crop.Height = Math.Min(crop.Height, 720);
                frame = CopyFrame(captured, crop);
                Interlocked.Increment(ref _captured);
                ulong hash = SampleHash(frame.Buffer, frame.Width, frame.Height, frame.Stride);
                if (!hashSet || lastHash != hash) Interlocked.Increment(ref _changed);
                hashSet = true; lastHash = hash;

                if (_detector is not null)
                {
                    // Inference uses the same worker; this guarantees at most one in-flight image.
                    frame.Detections = _detector.Detect(frame.Buffer, frame.Width, frame.Height, frame.Stride, .25f);
                    Interlocked.Increment(ref _inferred);
                }
                var old = Interlocked.Exchange(ref _latest, frame);
                old?.Dispose();
                frame = null;
            }
            catch (OperationCanceledException) when (token.IsCancellationRequested) { break; }
            catch (Exception ex)
            {
                _error = ex.Message;
                Interlocked.Increment(ref _errors);
                await Task.Delay(120, token).ConfigureAwait(false);
            }
            finally { frame?.Dispose(); }
        }
    }

    private static PendingFrame CopyFrame(Bitmap source, System.Drawing.Rectangle crop)
    {
        if (crop.Width <= 0 || crop.Height <= 0) throw new InvalidOperationException("Capture has no client area");
        using var normalized = new Bitmap(crop.Width, crop.Height, PixelFormat.Format32bppArgb);
        using (var g = Graphics.FromImage(normalized))
            g.DrawImage(source, new System.Drawing.Rectangle(0, 0, crop.Width, crop.Height), crop, GraphicsUnit.Pixel);

        int stride = checked(crop.Width * 4);
        byte[] buffer = ArrayPool<byte>.Shared.Rent(checked(stride * crop.Height));
        BitmapData? bits = null;
        try
        {
            bits = normalized.LockBits(new System.Drawing.Rectangle(0, 0, crop.Width, crop.Height),
                ImageLockMode.ReadOnly, PixelFormat.Format32bppArgb);
            for (int y = 0; y < crop.Height; y++)
                Marshal.Copy(IntPtr.Add(bits.Scan0, y * bits.Stride), buffer, y * stride, stride);
            return new PendingFrame(crop.Width, crop.Height, stride, buffer);
        }
        catch { ArrayPool<byte>.Shared.Return(buffer); throw; }
        finally { if (bits is not null) normalized.UnlockBits(bits); }
    }

    private static ulong SampleHash(byte[] pixels, int width, int height, int stride)
    {
        ulong hash = 14695981039346656037UL;
        for (int y = 0; y < height; y += Math.Max(1, height / 20))
        for (int x = 0; x < width; x += Math.Max(1, width / 30))
        {
            int p = y * stride + x * 4;
            hash = (hash ^ pixels[p]) * 1099511628211UL;
            hash = (hash ^ pixels[p + 1]) * 1099511628211UL;
        }
        return hash;
    }

    private void PreviewTick(object? sender, EventArgs e)
    {
        var frame = Interlocked.Exchange(ref _latest, null);
        if (frame is not null)
        {
            using (frame)
            {
                if (_bitmap is null || _bitmap.PixelWidth != frame.Width || _bitmap.PixelHeight != frame.Height)
                {
                    _bitmap = new WriteableBitmap(frame.Width, frame.Height, 96, 96, PixelFormats.Bgra32, null);
                    Preview.Source = _bitmap;
                    CaptureSurface.Width = Overlay.Width = frame.Width;
                    CaptureSurface.Height = Overlay.Height = frame.Height;
                }
                _bitmap.WritePixels(new Int32Rect(0, 0, frame.Width, frame.Height), frame.Buffer, frame.Stride, 0);
                DrawDetections(frame.Detections);
                EmptyMessage.Visibility = Visibility.Collapsed;
            }
        }
        var elapsed = _clock.Elapsed;
        if ((elapsed - _prevTime).TotalSeconds < .5) return;
        double seconds = (elapsed - _prevTime).TotalSeconds;
        long cap = Interlocked.Read(ref _captured), changed = Interlocked.Read(ref _changed), det = Interlocked.Read(ref _inferred);
        StatsText.Text = $"Capture {(cap - _prevCaptured) / seconds:F1} fps  |  Changed {(changed - _prevChanged) / seconds:F1}/s  |  Detect {(det - _prevInferred) / seconds:F1} fps  |  Errors {Interlocked.Read(ref _errors)}";
        if (_running) StatusText.Text = cap == 0 ? "Waiting for frames" : "Live";
        _prevTime = elapsed; _prevCaptured = cap; _prevChanged = changed; _prevInferred = det;
    }

    private void DrawDetections(IReadOnlyList<Detection> detections)
    {
        Overlay.Children.Clear();
        foreach (var d in detections)
        {
            if (_hidden.Contains(d.ClassId)) continue;
            var palette = new[] { Colors.Lime, Colors.Cyan, Colors.Orange, Colors.Magenta, Colors.Yellow, Colors.DeepSkyBlue };
            var color = palette[d.ClassId % palette.Length];
            var rect = new System.Windows.Shapes.Rectangle
            {
                Width = d.Width, Height = d.Height,
                Stroke = new SolidColorBrush(color), StrokeThickness = 2,
                IsHitTestVisible = false
            };
            Canvas.SetLeft(rect, d.X); Canvas.SetTop(rect, d.Y);
            Overlay.Children.Add(rect);
            var label = new TextBlock
            {
                Text = $"{d.Name} {d.Confidence:0.00}",
                Foreground = new SolidColorBrush(color),
                Background = new SolidColorBrush(System.Windows.Media.Color.FromArgb(210, 0, 0, 0)),
                FontSize = 15, FontWeight = FontWeights.SemiBold, Padding = new Thickness(3, 1, 3, 1)
            };
            // Center class label over detection box.
            label.Measure(new System.Windows.Size(double.PositiveInfinity, double.PositiveInfinity));
            Canvas.SetLeft(label, Math.Max(0, d.X + d.Width / 2 - label.DesiredSize.Width / 2));
            Canvas.SetTop(label, Math.Max(0, d.Y + d.Height / 2 - label.DesiredSize.Height / 2));
            Overlay.Children.Add(label);
        }
    }

    private sealed class PendingFrame(int width, int height, int stride, byte[] buffer) : IDisposable
    {
        public int Width { get; } = width;
        public int Height { get; } = height;
        public int Stride { get; } = stride;
        public byte[] Buffer { get; } = buffer;
        public IReadOnlyList<Detection> Detections { get; set; } = Array.Empty<Detection>();
        public void Dispose() => ArrayPool<byte>.Shared.Return(Buffer);
    }
}
