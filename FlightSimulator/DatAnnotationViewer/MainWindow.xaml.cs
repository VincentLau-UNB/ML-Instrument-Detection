using System.IO;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media.Imaging;
using System.Windows.Shapes;
using Microsoft.Win32;

namespace DatAnnotationViewer;

public partial class MainWindow : Window
{
    private string? _datFile;
    private List<ImageEntry> _images = new();
    private ImageEntry? _currentImage;
    private BitmapImage? _currentBitmap;
    // Zoom is applied by resizing the Image and Canvas, not by scaling their strokes.
    private double _displayScale = 1;
    private double _fitScale = 1;
    private bool _isFitMode = true;
    private const double FixedStrokeThickness = 2.0; // WPF device-independent pixels
    private const double MinFitZoom = 0.125;
    private const double MaxFitZoom = 16.0;
    // Mouse dragging changes only the ScrollViewer offsets. The image and overlay
    // remain in the same coordinate system, so their positions stay aligned.
    private bool _isPanning;
    private Point _panStartPoint;
    private double _panStartHorizontalOffset;
    private double _panStartVerticalOffset;

    public MainWindow(string datFile)
    {
        InitializeComponent();
        LoadDat(datFile);
    }

    private void LoadDat(string datFile)
    {
        ParseResult result;
        try
        {
            result = DatParser.Parse(datFile);
        }
        catch (Exception ex)
        {
            MessageBox.Show(this, $"Could not read the annotation file:\n{datFile}\n\n{ex.Message}",
                "Failed to Open DAT File", MessageBoxButton.OK, MessageBoxImage.Error);
            return;
        }

        _datFile = System.IO.Path.GetFullPath(datFile);
        _images = result.Images;
        DatPathText.Text = _datFile;
        DatPathText.ToolTip = _datFile;
        LegendList.ItemsSource = result.Legends;
        SearchBox.Text = string.Empty;
        RefreshImageList();

        var totalAnnotations = _images.Sum(i => i.Annotations.Count);
        var missingFiles = _images.Count(i => !File.Exists(i.FullPath));
        StatusText.Text = $"{_images.Count} image{(_images.Count == 1 ? "" : "s")} | " +
                          $"{totalAnnotations} annotation{(totalAnnotations == 1 ? "" : "s")} | " +
                          $"{result.Legends.Count} label{(result.Legends.Count == 1 ? "" : "s")} | " +
                          $"{missingFiles} missing image{(missingFiles == 1 ? "" : "s")} | " +
                          $"{result.InvalidRows} skipped row{(result.InvalidRows == 1 ? "" : "s")}";

        if (result.InvalidRows > 0)
        {
            var examples = string.Join(Environment.NewLine, result.InvalidExamples);
            MessageBox.Show(this,
                $"Valid records were loaded. {result.InvalidRows} invalid row{(result.InvalidRows == 1 ? " was" : "s were")} skipped.\n\n{examples}",
                "Some Rows Were Skipped", MessageBoxButton.OK, MessageBoxImage.Warning);
        }
    }

    private void OpenDat_Click(object sender, RoutedEventArgs e)
    {
        var dialog = new OpenFileDialog
        {
            Title = "Select a DAT Annotation File",
            Filter = "DAT annotation files (*.dat)|*.dat|All files (*.*)|*.*",
            CheckFileExists = true,
            InitialDirectory = _datFile is null ? null : System.IO.Path.GetDirectoryName(_datFile)
        };
        if (dialog.ShowDialog(this) == true)
            LoadDat(dialog.FileName);
    }

    private void SearchBox_TextChanged(object sender, TextChangedEventArgs e)
    {
        // Controls may not be initialized yet while XAML is loading.
        if (ImageList is not null)
            RefreshImageList();
    }

    private void RefreshImageList()
    {
        if (ImageList is null || SearchBox is null)
            return;

        var previouslySelected = _currentImage?.FullPath;
        var query = SearchBox.Text.Trim();
        var filtered = string.IsNullOrEmpty(query)
            ? _images
            : _images.Where(i =>
                    i.DisplayName.Contains(query, StringComparison.OrdinalIgnoreCase) ||
                    i.FullPath.Contains(query, StringComparison.OrdinalIgnoreCase) ||
                    i.Annotations.Any(a => a.TagName.Contains(query, StringComparison.OrdinalIgnoreCase)))
                .ToList();

        ImageList.ItemsSource = filtered;
        ImageList.SelectedItem = filtered.FirstOrDefault(i =>
                                     string.Equals(i.FullPath, previouslySelected, StringComparison.OrdinalIgnoreCase))
                                 ?? filtered.FirstOrDefault();

        if (ImageList.SelectedItem is null)
            ShowImage(null);
    }

    private void ImageList_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        // Changing the filtered list may temporarily clear the selection.
        ShowImage(ImageList.SelectedItem as ImageEntry);
    }

    private void ShowImage(ImageEntry? item)
    {
        if (PreviewImage is null || ImageLayer is null || OverlayCanvas is null)
            return;

        StopPanning();
        _currentImage = item;
        _currentBitmap = null;
        PreviewImage.Source = null;
        OverlayCanvas.Children.Clear();
        PreviewSurface.Width = 0;
        PreviewSurface.Height = 0;
        PreviewScroller.ScrollToHorizontalOffset(0);
        PreviewScroller.ScrollToVerticalOffset(0);
        ZoomText.Text = "—";
        AnnotationList.ItemsSource = item?.Annotations;
        ImageLayer.Visibility = Visibility.Collapsed;
        EmptyMessage.Visibility = Visibility.Visible;

        if (item is null)
        {
            ImageTitle.Text = "No Image Selected";
            ImageMeta.Text = "";
            EmptyMessage.Text = _images.Count == 0 ? "No valid images found in the DAT file" : "No images match your search";
            return;
        }

        ImageTitle.Text = item.DisplayName;
        ImageTitle.ToolTip = item.FullPath;
        ImageMeta.Text = item.FullPath;
        EmptyMessage.Text = "";

        if (!File.Exists(item.FullPath))
        {
            EmptyMessage.Text = $"Image file not found:\n{item.FullPath}";
            return;
        }

        try
        {
            // OnLoad releases the file handle after decoding so the image is not locked.
            var bitmap = new BitmapImage();
            bitmap.BeginInit();
            bitmap.CacheOption = BitmapCacheOption.OnLoad;
            bitmap.UriSource = new Uri(item.FullPath, UriKind.Absolute);
            bitmap.EndInit();
            bitmap.Freeze();

            _currentBitmap = bitmap;
            PreviewImage.Source = bitmap;
            ImageMeta.Text = $"{bitmap.PixelWidth} × {bitmap.PixelHeight} pixels | " +
                             $"{item.Annotations.Count} annotation{(item.Annotations.Count == 1 ? "" : "s")} | {item.FullPath}";
            ImageLayer.Visibility = Visibility.Visible;
            EmptyMessage.Visibility = Visibility.Collapsed;
            FitImageAndOverlay();
        }
        catch (Exception ex)
        {
            EmptyMessage.Text = $"Could not open image:\n{item.FullPath}\n\n{ex.Message}";
        }
    }

    private void PreviewHost_SizeChanged(object sender, SizeChangedEventArgs e)
    {
        if (_currentBitmap is null)
            return;

        UpdateFitScale();
        if (_isFitMode)
            ApplyZoom(_fitScale, resetScroll: true);
        else
            ApplyZoom(_displayScale, anchor: new Point(
                PreviewScroller.ViewportWidth / 2, PreviewScroller.ViewportHeight / 2));
    }

    private void UpdateFitScale()
    {
        if (_currentBitmap is null)
            return;

        // Reserve a little space to avoid a scrollbar at the fit-to-window scale.
        var availableWidth = PreviewScroller.ActualWidth - 20;
        var availableHeight = PreviewScroller.ActualHeight - 20;
        if (availableWidth > 0 && availableHeight > 0)
            _fitScale = Math.Min(availableWidth / _currentBitmap.PixelWidth,
                                 availableHeight / _currentBitmap.PixelHeight);
    }

    private void FitImageAndOverlay()
    {
        if (_currentBitmap is null)
            return;

        UpdateFitScale();
        _isFitMode = true;
        ApplyZoom(_fitScale, resetScroll: true);
    }

    private void FitZoom_Click(object sender, RoutedEventArgs e) => FitImageAndOverlay();

    private void ActualSizeZoom_Click(object sender, RoutedEventArgs e)
    {
        if (_currentBitmap is null)
            return;

        _isFitMode = false;
        ApplyZoom(1.0, anchor: new Point(
            PreviewScroller.ViewportWidth / 2, PreviewScroller.ViewportHeight / 2));
    }

    private void PreviewScroller_PreviewMouseLeftButtonDown(object sender, MouseButtonEventArgs e)
    {
        if (_currentBitmap is null || e.LeftButton != MouseButtonState.Pressed ||
            !IsSourceInsideImage(e.OriginalSource as DependencyObject))
            return;

        // Do not capture mouse clicks intended for the scrollbars. Also do not
        // begin a drag when the image already fits entirely inside the viewport.
        if (PreviewScroller.ScrollableWidth <= 0 && PreviewScroller.ScrollableHeight <= 0)
            return;

        _panStartPoint = e.GetPosition(PreviewScroller);
        _panStartHorizontalOffset = PreviewScroller.HorizontalOffset;
        _panStartVerticalOffset = PreviewScroller.VerticalOffset;
        _isPanning = PreviewScroller.CaptureMouse();
        if (_isPanning)
            e.Handled = true;
    }

    private void PreviewScroller_PreviewMouseMove(object sender, MouseEventArgs e)
    {
        if (!_isPanning)
            return;

        if (e.LeftButton != MouseButtonState.Pressed)
        {
            StopPanning();
            return;
        }

        var position = e.GetPosition(PreviewScroller);
        PreviewScroller.ScrollToHorizontalOffset(
            _panStartHorizontalOffset + _panStartPoint.X - position.X);
        PreviewScroller.ScrollToVerticalOffset(
            _panStartVerticalOffset + _panStartPoint.Y - position.Y);
        e.Handled = true;
    }

    private void PreviewScroller_PreviewMouseLeftButtonUp(object sender, MouseButtonEventArgs e)
    {
        if (!_isPanning)
            return;

        StopPanning();
        e.Handled = true;
    }

    private void PreviewScroller_LostMouseCapture(object sender, MouseEventArgs e)
    {
        // Also covers switching windows or other controls taking mouse capture.
        _isPanning = false;
    }

    private void StopPanning()
    {
        if (!_isPanning)
            return;

        _isPanning = false;
        if (PreviewScroller.IsMouseCaptured)
            PreviewScroller.ReleaseMouseCapture();
    }

    private bool IsSourceInsideImage(DependencyObject? source)
    {
        while (source is not null)
        {
            if (ReferenceEquals(source, ImageLayer))
                return true;

            source = System.Windows.Media.VisualTreeHelper.GetParent(source);
        }
        return false;
    }

    private void PreviewScroller_PreviewMouseWheel(object sender, MouseWheelEventArgs e)
    {
        if (_currentBitmap is null)
            return;

        // A wheel notch is 120 units on most mice. Positive delta zooms in.
        var factor = Math.Pow(1.2, e.Delta / 120.0);
        _isFitMode = false;
        ApplyZoom(_displayScale * factor, anchor: e.GetPosition(PreviewScroller));
        e.Handled = true;
    }

    private void ApplyZoom(double requestedScale, Point? anchor = null, bool resetScroll = false)
    {
        if (_currentBitmap is null || PreviewScroller is null || ImageLayer is null || PreviewSurface is null)
            return;

        // Zoom limits are relative to the fitted view. Keep 100% available as well.
        var minScale = Math.Min(_fitScale * MinFitZoom, 1.0);
        var maxScale = Math.Max(_fitScale * MaxFitZoom, 1.0);
        if (!double.IsFinite(requestedScale))
            return;
        var nextScale = Math.Clamp(requestedScale, minScale, maxScale);
        if (nextScale <= 0)
            return;

        // Convert the anchor's current screen coordinate to original-image pixels.
        // This is the point that should remain beneath the mouse after zooming.
        var imageX = 0.0;
        var imageY = 0.0;
        if (anchor is Point position && _displayScale > 0)
        {
            imageX = (position.X + PreviewScroller.HorizontalOffset - Canvas.GetLeft(ImageLayer)) / _displayScale;
            imageY = (position.Y + PreviewScroller.VerticalOffset - Canvas.GetTop(ImageLayer)) / _displayScale;
        }

        _displayScale = nextScale;
        ImageLayer.Width = _currentBitmap.PixelWidth * nextScale;
        ImageLayer.Height = _currentBitmap.PixelHeight * nextScale;
        LayoutPreviewSurface();
        DrawOverlay();
        ZoomText.Text = $"{_displayScale * 100:0.#}%";

        // Let the ScrollViewer recalculate ExtentWidth/Height before setting offsets.
        PreviewScroller.UpdateLayout();
        if (resetScroll)
        {
            PreviewScroller.ScrollToHorizontalOffset(0);
            PreviewScroller.ScrollToVerticalOffset(0);
        }
        else if (anchor is Point positionAfterZoom)
        {
            PreviewScroller.ScrollToHorizontalOffset(
                Canvas.GetLeft(ImageLayer) + imageX * nextScale - positionAfterZoom.X);
            PreviewScroller.ScrollToVerticalOffset(
                Canvas.GetTop(ImageLayer) + imageY * nextScale - positionAfterZoom.Y);
        }
    }

    private void LayoutPreviewSurface()
    {
        // Center a small image; permit scrolling when the image exceeds the viewport.
        var width = Math.Max(PreviewScroller.ViewportWidth, ImageLayer.Width);
        var height = Math.Max(PreviewScroller.ViewportHeight, ImageLayer.Height);
        PreviewSurface.Width = width;
        PreviewSurface.Height = height;
        Canvas.SetLeft(ImageLayer, (width - ImageLayer.Width) / 2);
        Canvas.SetTop(ImageLayer, (height - ImageLayer.Height) / 2);
    }

    private void OverlayOption_Changed(object sender, RoutedEventArgs e) => DrawOverlay();

    private void AnnotationList_SelectionChanged(object sender, SelectionChangedEventArgs e) => DrawOverlay();

    private void DrawOverlay()
    {
        if (OverlayCanvas is null || _currentImage is null || _currentBitmap is null ||
            ShowCrosses is null || ShowRectangles is null)
            return;

        OverlayCanvas.Children.Clear();
        if (_displayScale <= 0)
            return;

        var selected = AnnotationList?.SelectedItem as Annotation;
        var drawCrosses = ShowCrosses.IsChecked == true;
        var drawRects = ShowRectangles.IsChecked == true;

        foreach (var annotation in _currentImage.Annotations)
        {
            var emphasized = ReferenceEquals(annotation, selected);
            // Selection changes opacity, not line width. Zoom never thickens strokes.
            var opacity = selected is null || emphasized ? 1.0 : 0.30;
            var color = annotation.ColorBrush;

            if (drawRects)
            {
                var rectangle = new Rectangle
                {
                    Width = annotation.BoxWidth * _displayScale,
                    Height = annotation.BoxHeight * _displayScale,
                    Stroke = color,
                    StrokeThickness = FixedStrokeThickness,
                    Opacity = opacity,
                    Fill = System.Windows.Media.Brushes.Transparent,
                    SnapsToDevicePixels = true
                };
                Canvas.SetLeft(rectangle, annotation.BoxLeft * _displayScale);
                Canvas.SetTop(rectangle, annotation.BoxTop * _displayScale);
                OverlayCanvas.Children.Add(rectangle);
            }

            if (drawCrosses)
            {
                var x = annotation.CenterX * _displayScale;
                var y = annotation.CenterY * _displayScale;
                // Crosshair arm length follows image zoom; line thickness does not.
                // At fit scale it is 10 (13 when selected) screen DIPs.
                var radius = (emphasized ? 13.0 : 10.0) * _displayScale / _fitScale;
                OverlayCanvas.Children.Add(new Line
                {
                    X1 = x - radius, Y1 = y, X2 = x + radius, Y2 = y,
                    Stroke = color, StrokeThickness = FixedStrokeThickness,
                    Opacity = opacity, SnapsToDevicePixels = true
                });
                OverlayCanvas.Children.Add(new Line
                {
                    X1 = x, Y1 = y - radius, X2 = x, Y2 = y + radius,
                    Stroke = color, StrokeThickness = FixedStrokeThickness,
                    Opacity = opacity, SnapsToDevicePixels = true
                });
            }
        }
    }
}
