using System.Globalization;
using System.Text.Json;

namespace MachineLearning.SampleImageCollector
{
    internal static class ManifestHelper
    {
        public static void ConvertToNdjson(
            string datFile,
            string ndjsonFile,
            string[] classNames,
            int trainCount,
            int valCount,
            int testCount,
            int seed = 42)
        {
            var images = new List<(string File, int W, int H, List<object[]> Boxes)>();
            string inputDir = Path.GetDirectoryName(Path.GetFullPath(datFile))!;
            string outputDir = Path.GetDirectoryName(Path.GetFullPath(ndjsonFile))!;
            var ci = CultureInfo.InvariantCulture;
            var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

            foreach (string line in File.ReadLines(datFile))
            {
                if (string.IsNullOrWhiteSpace(line)) continue;
                var p = line.Split('\t');

                if (line[0] != '\t')
                {
                    if (p.Length != 10) throw new FormatException("Invalid image record.");

                    string file = Path.GetFullPath(Path.Combine(inputDir, p[0]));
                    if (!seen.Add(file)) throw new Exception($"Duplicate image: {file}");

                    images.Add((
                        Path.GetRelativePath(outputDir, file).Replace('\\', '/'),
                        int.Parse(p[8], ci),
                        int.Parse(p[9], ci),
                        new List<object[]>()));
                }
                else
                {
                    if (images.Count == 0 || p.Length != 8)
                        throw new FormatException("Invalid annotation record.");

                    int cls = Array.IndexOf(classNames, p[1]);
                    if (cls < 0) throw new Exception($"Unknown class: {p[1]}");

                    var img = images[^1];
                    double x = double.Parse(p[4], ci);
                    double y = double.Parse(p[5], ci);
                    double w = double.Parse(p[6], ci);
                    double h = double.Parse(p[7], ci);

                    if (img.W <= 0 || img.H <= 0 || w <= 0 || h <= 0 ||
                        x < 0 || y < 0 || x + w > img.W || y + h > img.H)
                        throw new FormatException($"Invalid box: {img.File}");

                    img.Boxes.Add(new object[]
                    {
                cls, (x + w / 2) / img.W, (y + h / 2) / img.H,
                w / img.W, h / img.H
                    });
                }
            }

            int total = trainCount + valCount + testCount;
            if (trainCount < 0 || valCount < 0 || testCount < 0 ||
                total > images.Count)
                throw new ArgumentException("Invalid image counts.");

            var random = new Random(seed);
            var selected = images.OrderBy(_ => random.Next()).Take(total).ToArray();

            Directory.CreateDirectory(outputDir);
            using var writer = new StreamWriter(ndjsonFile);

            writer.WriteLine(JsonSerializer.Serialize(new
            {
                type = "dataset",
                task = "detect",
                name = Path.GetFileNameWithoutExtension(datFile),
                class_names = classNames.Select((name, id) => (name, id))
                                        .ToDictionary(x => x.id.ToString(), x => x.name)
            }));

            for (int i = 0; i < selected.Length; i++)
            {
                var img = selected[i];
                string split = i < trainCount ? "train" :
                               i < trainCount + valCount ? "val" : "test";

                writer.WriteLine(JsonSerializer.Serialize(new
                {
                    type = "image",
                    file = img.File,
                    width = img.W,
                    height = img.H,
                    split,
                    annotations = new { boxes = img.Boxes }
                }));
            }
        }
    }
}