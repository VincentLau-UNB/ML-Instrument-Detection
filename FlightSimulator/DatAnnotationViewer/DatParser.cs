using System.Globalization;
using System.IO;
using System.Windows.Media;

namespace DatAnnotationViewer;

public static class DatParser
{
    // Use six distinguishable colors; label names come from the DAT content.
    private static readonly Color[] Palette =
    [
        Color.FromRgb(255, 88, 88),
        Color.FromRgb(55, 171, 255),
        Color.FromRgb(46, 217, 148),
        Color.FromRgb(255, 194, 65),
        Color.FromRgb(182, 120, 255),
        Color.FromRgb(255, 119, 195)
    ];

    public static ParseResult Parse(string datFile)
    {
        var datFullPath = Path.GetFullPath(datFile);
        var datFolder = Path.GetDirectoryName(datFullPath)
            ?? throw new InvalidOperationException("Could not determine the DAT file directory.");

        // Each image is represented by one header line, followed by TAB-indented annotations.
        // No dictionary lookup or merging by path is needed.
        var images = new List<ImageEntry>();
        ImageEntry? currentImage = null;
        var invalidExamples = new List<string>();
        var invalidCount = 0;
        var lineNo = 0;

        // Stream the file as UTF-8 (with optional BOM) instead of loading it all at once.
        foreach (var line in File.ReadLines(datFullPath))
        {
            lineNo++;
            if (string.IsNullOrWhiteSpace(line))
                continue;

            if (line[0] != '\t')
            {
                // Every nonempty line without a leading TAB begins a new image record.
                // An invalid image header must not cause subsequent annotations to attach to the previous image.
                currentImage = null;
                var fields = line.Split('\t');

                // filename + headX/Y/Z + headHeading/Pitch/Roll + FOV + imageWidth/Height
                if (fields.Length != 10)
                {
                    Bad($"Image header must have 10 fields; found {fields.Length}.");
                    continue;
                }

                var rawFilename = fields[0].Trim().Trim('"');
                if (rawFilename.Length == 0)
                {
                    Bad("Image file name is empty.");
                    continue;
                }

                string imagePath;
                try
                {
                    imagePath = Path.GetFullPath(
                        Path.IsPathRooted(rawFilename)
                            ? rawFilename
                            : Path.Combine(datFolder, rawFilename));
                }
                catch (Exception ex) when (ex is ArgumentException or NotSupportedException or PathTooLongException)
                {
                    Bad("Invalid image path.");
                    continue;
                }

                // The remaining nine fields are image metadata; the viewer does not use or parse them.
                currentImage = new ImageEntry { FullPath = imagePath };
                images.Add(currentImage);
            }
            else
            {
                // One indentation TAB followed by tagName, centerX/Y, and boxLeft/Top/Width/Height.
                // Splitting yields eight items, with an empty first item.
                var fields = line.Split('\t');
                if (currentImage is null)
                {
                    Bad("Annotation has no preceding valid image header.");
                    continue;
                }

                if (fields.Length != 8 || fields[0].Length != 0)
                {
                    Bad($"Annotation must start with one TAB and contain 7 fields; found {fields.Length - 1}.");
                    continue;
                }

                var tag = fields[1].Trim();
                if (tag.Length == 0)
                {
                    Bad("Annotation label is empty.");
                    continue;
                }

                if (!TryFinite(fields[2], out var centerX) ||
                    !TryFinite(fields[3], out var centerY) ||
                    !TryFinite(fields[4], out var left) ||
                    !TryFinite(fields[5], out var top) ||
                    !TryFinite(fields[6], out var width) ||
                    !TryFinite(fields[7], out var height) ||
                    width <= 0 || height <= 0)
                {
                    Bad("Invalid coordinates or non-positive bounding box width/height.");
                    continue;
                }

                currentImage.Annotations.Add(new Annotation
                {
                    TagName = tag,
                    CenterX = centerX,
                    CenterY = centerY,
                    BoxLeft = left,
                    BoxTop = top,
                    BoxWidth = width,
                    BoxHeight = height
                });
            }
        }

        // Sort labels so their assigned colors remain stable when reopening the same DAT.
        var tagNames = images
            .SelectMany(i => i.Annotations)
            .Select(a => a.TagName)
            .Distinct(StringComparer.OrdinalIgnoreCase)
            .OrderBy(t => t, StringComparer.OrdinalIgnoreCase)
            .ToList();

        var brushes = new Dictionary<string, Brush>(StringComparer.OrdinalIgnoreCase);
        for (var i = 0; i < tagNames.Count; i++)
        {
            var brush = new SolidColorBrush(Palette[i % Palette.Length]);
            brush.Freeze();
            brushes.Add(tagNames[i], brush);
        }

        foreach (var annotation in images.SelectMany(i => i.Annotations))
            annotation.ColorBrush = brushes[annotation.TagName];

        var legends = tagNames.Select(tag => new LegendEntry
        {
            Name = tag,
            ColorBrush = brushes[tag],
            Count = images.Sum(image => image.Annotations.Count(
                a => string.Equals(a.TagName, tag, StringComparison.OrdinalIgnoreCase)))
        }).ToList();

        return new ParseResult
        {
            Images = images
                .OrderBy(i => i.DisplayName, StringComparer.OrdinalIgnoreCase)
                .ThenBy(i => i.FullPath, StringComparer.OrdinalIgnoreCase)
                .ToList(),
            Legends = legends,
            InvalidRows = invalidCount,
            InvalidExamples = invalidExamples
        };

        void Bad(string reason)
        {
            invalidCount++;
            if (invalidExamples.Count < 8)
                invalidExamples.Add($"Line {lineNo}: {reason}");
        }
    }

    private static bool TryFinite(string text, out double value)
    {
        // Values may use invariant decimal separators or the local culture.
        const NumberStyles style = NumberStyles.Float;
        var trimmed = text.Trim();
        var parsed = double.TryParse(trimmed, style, CultureInfo.InvariantCulture, out value)
                     || double.TryParse(trimmed, style, CultureInfo.CurrentCulture, out value);
        return parsed && double.IsFinite(value);
    }
}
