using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace VirtualDesktopCaptureTest;

public sealed record Detection(int ClassId, string Name, float Confidence, float X, float Y, float Width, float Height);

// YOLO26 end-to-end detection ONNX: [1, N, 6] = x1,y1,x2,y2,score,class.
// Input: NCHW FP32, RGB in [0,1], letterboxed; never do additional NMS.
public sealed class YoloDetector : IDisposable
{
    private readonly InferenceSession _session;
    private readonly string _inputName;
    private readonly int _width, _height;
    public string[] Classes { get; }
    public int InputWidth => _width;
    public int InputHeight => _height;

    public YoloDetector(string path)
    {
        var opts = new SessionOptions { GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
            IntraOpNumThreads = Math.Max(1, Environment.ProcessorCount / 2) };
        _session = new InferenceSession(path, opts);
        var input = _session.InputMetadata.First();
        _inputName = input.Key;
        var dims = input.Value.Dimensions;
        if (dims.Length != 4 || dims[1] != 3 || dims[2] <= 0 || dims[3] <= 0)
            throw new NotSupportedException("Expected fixed-shape NCHW RGB ONNX input [1,3,H,W].");
        _height = dims[2]; _width = dims[3];
        Classes = ParseNames(_session.ModelMetadata.CustomMetadataMap);
        var output = _session.OutputMetadata.First().Value.Dimensions;
        if (output.Length != 3 || (output[2] != 6 && output[2] != -1 && output[2] != 0))
            throw new NotSupportedException("Expected YOLO26 end-to-end output [1,N,6]. Export with nms=False and end2end=True.");
    }

    private static string[] ParseNames(IReadOnlyDictionary<string, string> metadata)
    {
        if (!metadata.TryGetValue("names", out var names)) return Array.Empty<string>();
        try
        {
            using var doc = JsonDocument.Parse(names.Replace('\'', '"'));
            if (doc.RootElement.ValueKind == JsonValueKind.Array)
                return doc.RootElement.EnumerateArray().Select(x => x.GetString() ?? "?").ToArray();
            if (doc.RootElement.ValueKind == JsonValueKind.Object)
                return doc.RootElement.EnumerateObject()
                    .OrderBy(x => int.TryParse(x.Name, out int i) ? i : int.MaxValue)
                    .Select(x => x.Value.GetString() ?? "?").ToArray();
        }
        catch (JsonException) { /* ONNX metadata sometimes uses Python dict syntax. */ }
        var matches = Regex.Matches(names, @"(\d+)\s*:\s*['""]([^'""]+)['""]");
        if (matches.Count > 0)
        {
            var entries = matches.Select(m => (Id: int.Parse(m.Groups[1].Value), Name: m.Groups[2].Value)).ToArray();
            var result = new string[entries.Max(x => x.Id) + 1];
            for (int i = 0; i < result.Length; i++) result[i] = $"Class {i}";
            foreach (var entry in entries) result[entry.Id] = entry.Name;
            return result;
        }
        return Array.Empty<string>();
    }

    public IReadOnlyList<Detection> Detect(byte[] bgra, int width, int height, int stride, float threshold)
    {
        int plane = checked(_width * _height);
        var input = new DenseTensor<float>(new[] { 1, 3, _height, _width });
        float scale = Math.Min((float)_width / width, (float)_height / height);
        int resizedW = Math.Max(1, Math.Min(_width, (int)Math.Round(width * scale)));
        int resizedH = Math.Max(1, Math.Min(_height, (int)Math.Round(height * scale)));
        int padX = (_width - resizedW) / 2;
        int padY = (_height - resizedH) / 2;

        // Fill with Ultralytics letterbox gray (114 / 255).
        input.Buffer.Span.Fill(114f / 255f);
        var data = input.Buffer.Span;
        // Bilinear resize of the captured BGRA frame; fuse RGB normalization and NCHW layout.
        for (int y = 0; y < resizedH; y++)
        {
            float fy = Math.Clamp((y + .5f) * height / resizedH - .5f, 0f, height - 1f);
            int y0 = (int)fy, y1 = Math.Min(y0 + 1, height - 1);
            float wy = fy - y0;
            for (int x = 0; x < resizedW; x++)
            {
                float fx = Math.Clamp((x + .5f) * width / resizedW - .5f, 0f, width - 1f);
                int x0 = (int)fx, x1 = Math.Min(x0 + 1, width - 1);
                float wx = fx - x0;
                int p00 = y0 * stride + x0 * 4, p01 = y0 * stride + x1 * 4;
                int p10 = y1 * stride + x0 * 4, p11 = y1 * stride + x1 * 4;
                int outIdx = (y + padY) * _width + x + padX;
                for (int rgb = 0; rgb < 3; rgb++)
                {
                    int bgr = 2 - rgb;
                    float upper = bgra[p00 + bgr] * (1 - wx) + bgra[p01 + bgr] * wx;
                    float lower = bgra[p10 + bgr] * (1 - wx) + bgra[p11 + bgr] * wx;
                    data[rgb * plane + outIdx] = (upper * (1 - wy) + lower * wy) / 255f;
                }
            }
        }
        using var results = _session.Run(new[] { NamedOnnxValue.CreateFromTensor(_inputName, input) });
        var output = results.First().AsTensor<float>();
        var shape = output.Dimensions;
        if (shape.Length != 3 || shape[2] != 6)
            throw new NotSupportedException($"Unexpected output, expected [1,N,6].");

        // Use ACTUAL rounded letterbox scale, and clip to image boundaries.
        float scaleX = (float)resizedW / width, scaleY = (float)resizedH / height;
        var detections = new List<Detection>();
        for (int i = 0; i < shape[1]; i++)
        {
            float confidence = output[0, i, 4];
            if (!float.IsFinite(confidence) || confidence < threshold) continue;
            int cls = (int)output[0, i, 5];
            if (cls < 0) continue;
            float x1 = Math.Clamp((output[0, i, 0] - padX) / scaleX, 0, width);
            float y1 = Math.Clamp((output[0, i, 1] - padY) / scaleY, 0, height);
            float x2 = Math.Clamp((output[0, i, 2] - padX) / scaleX, 0, width);
            float y2 = Math.Clamp((output[0, i, 3] - padY) / scaleY, 0, height);
            if (!(x2 > x1 && y2 > y1)) continue;
            detections.Add(new Detection(cls,
                cls < Classes.Length ? Classes[cls] : $"Class {cls}",
                confidence, x1, y1, x2 - x1, y2 - y1));
        }
        return detections;
    }

    public void Dispose() => _session.Dispose();
}
