using System.Globalization;
using System.IO;
using System.Windows.Media;

namespace DatAnnotationViewer;

public sealed class Annotation
{
    public required string TagName { get; init; }
    public required double CenterX { get; init; }
    public required double CenterY { get; init; }
    public required double BoxLeft { get; init; }
    public required double BoxTop { get; init; }
    public required double BoxWidth { get; init; }
    public required double BoxHeight { get; init; }

    // Assign a color based on the label names found in the DAT file.
    public Brush ColorBrush { get; set; } = Brushes.White;

    public string CenterText => $"Center: ({Fmt(CenterX)}, {Fmt(CenterY)})";
    public string BoxText => $"Box (x, y, w, h): ({Fmt(BoxLeft)}, {Fmt(BoxTop)}, {Fmt(BoxWidth)}, {Fmt(BoxHeight)})";

    private static string Fmt(double n) => n.ToString("0.##", CultureInfo.CurrentCulture);
}

public sealed class ImageEntry
{
    public required string FullPath { get; init; }
    public List<Annotation> Annotations { get; } = new();

    public string DisplayName => Path.GetFileName(FullPath);
    public string AnnotationCountText => $"{Annotations.Count} annotation{(Annotations.Count == 1 ? "" : "s")}";
}

public sealed class LegendEntry
{
    public required string Name { get; init; }
    public required Brush ColorBrush { get; init; }
    public required int Count { get; init; }

    public string CountText => $"{Count}";
}

public sealed class ParseResult
{
    public required List<ImageEntry> Images { get; init; }
    public required List<LegendEntry> Legends { get; init; }
    public required int InvalidRows { get; init; }
    public required List<string> InvalidExamples { get; init; }
}
