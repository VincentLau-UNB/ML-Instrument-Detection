namespace CockpitGeometry;

public static class InstrumentGeometry
{
    public readonly record struct Vec2(double X, double Y);

    public readonly record struct Vec3(double X, double Y, double Z)
    {
        public static Vec3 UnitX => new(1, 0, 0);
        public static Vec3 UnitY => new(0, 1, 0);
        public static Vec3 UnitZ => new(0, 0, 1);
        public double LengthSquared => Dot(this, this);
        public double Length => Math.Sqrt(LengthSquared);
        public bool IsFinite => double.IsFinite(X) && double.IsFinite(Y) && double.IsFinite(Z);
        public Vec3 Normalized()
        {
            double length = Length;
            if (!IsFinite || !double.IsFinite(length) || length <= 0)
                throw new ArgumentException("Normalized Error.");
            return this / length;
        }
        public double this[int i] => i switch { 0 => X, 1 => Y, 2 => Z, _ => throw new IndexOutOfRangeException() };
        public static Vec3 operator +(Vec3 a, Vec3 b) => new(a.X + b.X, a.Y + b.Y, a.Z + b.Z);
        public static Vec3 operator -(Vec3 a, Vec3 b) => new(a.X - b.X, a.Y - b.Y, a.Z - b.Z);
        public static Vec3 operator -(Vec3 a) => new(-a.X, -a.Y, -a.Z);
        public static Vec3 operator *(Vec3 a, double b) => new(a.X * b, a.Y * b, a.Z * b);
        public static Vec3 operator *(double b, Vec3 a) => a * b;
        public static Vec3 operator /(Vec3 a, double b) => a * (1 / b);
        public static double Dot(Vec3 a, Vec3 b) => a.X * b.X + a.Y * b.Y + a.Z * b.Z;
        public static Vec3 Cross(Vec3 a, Vec3 b) => new(a.Y * b.Z - a.Z * b.Y, a.Z * b.X - a.X * b.Z, a.X * b.Y - a.Y * b.X);
    }

    public enum FovAxis { Horizontal, Vertical }

    public sealed class Intrinsics
    {
        public int Width { get; }
        public int Height { get; }
        public double Fx { get; }
        public double Fy { get; }
        public double Cx { get; }
        public double Cy { get; }

        public Intrinsics(int width, int height, double fx, double fy, double cx, double cy)
        {
            if (width <= 0 || height <= 0) throw new ArgumentOutOfRangeException("Intrinsics Width/Height Error.");
            Positive(fx, nameof(fx)); Positive(fy, nameof(fy));
            Finite(cx, nameof(cx)); Finite(cy, nameof(cy));
            Width = width; Height = height; Fx = fx; Fy = fy; Cx = cx; Cy = cy;
        }

        public static Intrinsics FromFov(int width, int height, double fovDegrees, FovAxis axis)
        {
            if (!double.IsFinite(fovDegrees) || fovDegrees <= 0 || fovDegrees >= 180)
                throw new ArgumentOutOfRangeException(nameof(fovDegrees), "FOV Out of Range (0,180).");
            if (axis != FovAxis.Horizontal && axis != FovAxis.Vertical)
                throw new ArgumentOutOfRangeException(nameof(axis));
            double extent = axis == FovAxis.Horizontal ? width : height;
            double f = extent / (2 * Math.Tan(Rad(fovDegrees) / 2));
            return new Intrinsics(width, height, f, f, width / 2.0, height / 2.0);
        }

        public Intrinsics CropAndResize(double left, double top, double cropWidth, double cropHeight, int newWidth, int newHeight)
        {
            Finite(left, nameof(left)); Finite(top, nameof(top));
            Positive(cropWidth, nameof(cropWidth)); Positive(cropHeight, nameof(cropHeight));
            if (left < 0 || top < 0 || left + cropWidth > Width || top + cropHeight > Height)
                throw new ArgumentException("Crop Parameters Invalid.");
            double sx = newWidth / cropWidth, sy = newHeight / cropHeight;
            return new Intrinsics(newWidth, newHeight, Fx * sx, Fy * sy, (Cx - left) * sx, (Cy - top) * sy);
        }
    }

    public sealed class Camera
    {
        public Vec3 Position { get; }
        public Vec3 Right { get; }
        public Vec3 Up { get; }
        public Vec3 Back { get; }
        public Vec3 Forward => -Back;
        public Intrinsics K { get; }
        public double NearMeters { get; }

        private Camera(Vec3 position, Vec3 right, Vec3 up, Vec3 back, Intrinsics k, double nearMeters)
        {
            if (!position.IsFinite) throw new ArgumentException("Nonfinite Camera Position.");
            if (k is null) throw new ArgumentNullException(nameof(k));
            Positive(nearMeters, nameof(nearMeters));
            if (!right.IsFinite || !up.IsFinite || !back.IsFinite ||
                Math.Abs(right.Length - 1) > 1e-8 || Math.Abs(up.Length - 1) > 1e-8 ||
                Math.Abs(back.Length - 1) > 1e-8 || Math.Abs(Vec3.Dot(right, up)) > 1e-8 ||
                (Vec3.Cross(right, up) - back).Length > 1e-8)
                throw new ArgumentException("Camera basis must be orthonormal and right-handed: right x up = back.");
            Position = position; Right = right; Up = up; Back = back; K = k; NearMeters = nearMeters;
        }

        public static Camera FromBasis(Vec3 position, Vec3 right, Vec3 up, Vec3 back,
            Intrinsics intrinsics, double nearMeters = 0.001) =>
            new(position, right, up, back, intrinsics, nearMeters);

        public static Camera FromHeadingPitchRoll(Vec3 position, double headingDegrees, double pitchDegrees, double rollDegrees,
            Intrinsics intrinsics, double nearMeters = 0.001)
        {
            Finite(headingDegrees, nameof(headingDegrees)); Finite(pitchDegrees, nameof(pitchDegrees));
            Finite(rollDegrees, nameof(rollDegrees));
            double h = Rad(headingDegrees % 360), p = Rad(pitchDegrees % 360), r = Rad(rollDegrees % 360);

            Vec3 Rotate(Vec3 a)
            {
                a = new Vec3(Math.Cos(r) * a.X + Math.Sin(r) * a.Y,
                    -Math.Sin(r) * a.X + Math.Cos(r) * a.Y, a.Z);
                a = new Vec3(a.X, Math.Cos(p) * a.Y - Math.Sin(p) * a.Z,
                    Math.Sin(p) * a.Y + Math.Cos(p) * a.Z);
                return new Vec3(Math.Cos(h) * a.X - Math.Sin(h) * a.Z, a.Y,
                    Math.Sin(h) * a.X + Math.Cos(h) * a.Z);
            }
            return new Camera(position, Rotate(Vec3.UnitX), Rotate(Vec3.UnitY), Rotate(Vec3.UnitZ),
                intrinsics, nearMeters);
        }

        public Vec3 PixelRay(Vec2 pixel)
        {
            CheckPixel(pixel);
            return (Right * ((pixel.X - K.Cx) / K.Fx) +
                Up * ((K.Cy - pixel.Y) / K.Fy) - Back).Normalized();
        }

        public PointProjection ProjectPoint(Vec3 point)
        {
            if (!point.IsFinite) throw new ArgumentException("Nonfinite Point.");
            Vec3 q = point - Position;
            double depth = -Vec3.Dot(Back, q);
            if (depth <= NearMeters) return new PointProjection(null, depth, false);
            Vec2 pixel = new(K.Cx + K.Fx * Vec3.Dot(Right, q) / depth,
                K.Cy - K.Fy * Vec3.Dot(Up, q) / depth);
            CheckPixel(pixel);
            return new PointProjection(pixel, depth, InViewport(pixel, K));
        }
    }

    public sealed record PointProjection(Vec2? Pixel, double DepthMeters, bool IsInsideImage);
    public sealed record Observation(Camera Camera, Vec2 Pixel, double SigmaPixels = 1.0);

    public sealed record TriangulationOptions
    {
        public double? OutlierThresholdSigma { get; init; }
        public double MinimumInlierFraction { get; init; } = 0.6;
        public int MaxPairHypotheses { get; init; } = 2048;
        public double MinimumBaselineMeters { get; init; } = 1e-6;
        public double MinimumParallaxDegrees { get; init; } = 0.1;
        public double MaximumConditionNumber { get; init; } = 1e10;
        public int MaxIterations { get; init; } = 100;
        public bool InflateCovarianceWithResiduals { get; init; } = true;
    }

    public sealed record ObservationResidual(int Index, Vec2? PredictedPixel,
        double ErrorPixels, double NormalizedError, double DepthMeters, bool Used);

    public sealed record TriangulationResult(
        Vec3 CenterMeters,
        Vec3 StandardDeviationMeters,
        double[,] CovarianceMetersSquared,
        double RmsReprojectionPixels,
        double MaxReprojectionPixels,
        double ReducedChiSquared,
        double CovarianceInflation,
        double MaxParallaxDegrees,
        double MaxBaselineMeters,
        double ConditionNumber,
        int Iterations,
        int[] UsedObservationIndices,
        ObservationResidual[] Residuals,
        string[] Warnings);

    public static TriangulationResult Triangulate(IReadOnlyList<Observation> observations, TriangulationOptions? options = null)
    {
        if (observations is null || observations.Count < 2)
            throw new ArgumentException("TriangulationResult: Multiple Observations Required.");
        var o = observations.ToArray();
        var settings = options ?? new TriangulationOptions();
        Validate(settings);
        foreach (var item in o)
        {
            if (item is null || item.Camera is null) throw new ArgumentException("Null Observation/Camera.");
            CheckPixel(item.Pixel); Positive(item.SigmaPixels, nameof(item.SigmaPixels));
        }
        int[] used = Enumerable.Range(0, o.Length).ToArray();
        Vec3[] rays = o.Select(v => v.Camera.PixelRay(v.Pixel)).ToArray();
        var warnings = new List<string>();
        Vec3 center;
        if (settings.OutlierThresholdSigma is double threshold && o.Length > 2)
        {
            var consensus = FindConsensus(o, rays, settings, threshold);
            used = consensus.Indices; center = consensus.Center;
            if ((long)o.Length * (o.Length - 1) / 2 > settings.MaxPairHypotheses)
                warnings.Add("Pair hypotheses were sampled deterministically; consensus is not exhaustive.");
        }
        else if (!RaySeed(o, rays, used, out center))
            throw new InvalidOperationException("Degenerate Rays: Depth NOT Observable.");

        int totalIterations = 0;

        while (true)
        {
            CheckGeometry(o, rays, used, settings);
            (center, int iterations) = Refine(o, used, center, settings.MaxIterations);
            totalIterations += iterations;
            if (settings.OutlierThresholdSigma is not double gate || o.Length == 2) break;
            int[] next = used.Where(i => NormalizedError(o[i], center) <= gate).ToArray();
            if (next.Length == used.Length) break;
            RequireConsensus(next.Length, o.Length, settings);
            used = next;
        }
        var geometry = CheckGeometry(o, rays, used, settings);
        Evaluate(o, used, center, out double cost, out double[,] information, out _);
        if (!TryInverse(information, 1 / settings.MaximumConditionNumber, out var covariance, out double condition))
            throw new InvalidOperationException("Ill-Conditioned Triangulation. Increase Camera Baseline.");
        double chi2 = cost / (2 * used.Length - 3);
        double inflation = settings.InflateCovarianceWithResiduals ? Math.Max(1, chi2) : 1;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) covariance[i, j] *= inflation;
        var usedSet = new HashSet<int>(used);
        var residuals = o.Select((item, i) =>
        {
            var projected = item.Camera.ProjectPoint(center);
            double error = projected.Pixel is Vec2 pixel ? Distance(pixel, item.Pixel) : double.PositiveInfinity;
            return new ObservationResidual(i, projected.Pixel, error, error / item.SigmaPixels,
                projected.DepthMeters, usedSet.Contains(i));
        }).ToArray();
        if (used.Length < o.Length) warnings.Add("Outliers were excluded. Covariance is conditional on this selected set.");
        if (used.Length == 2) warnings.Add("Only two accepted views: an incorrect correspondence cannot be reliably detected.");
        if (geometry.Parallax < 1) warnings.Add("Parallax is below 1 degree; depth is sensitive to small input errors.");
        if (chi2 > 4) warnings.Add("Residuals exceed the supplied pixel noise: check annotations, pose, FOV, and coordinate frames.");
        warnings.Add("Covariance assumes exact camera poses/intrinsics and independent pixel noise; it excludes systematic errors.");
        double rms = Math.Sqrt(residuals.Where(x => x.Used).Sum(x => x.ErrorPixels * x.ErrorPixels) / used.Length);
        return new TriangulationResult(center,
            new Vec3(Math.Sqrt(Math.Max(0, covariance[0, 0])), Math.Sqrt(Math.Max(0, covariance[1, 1])),
                Math.Sqrt(Math.Max(0, covariance[2, 2]))), covariance, rms,
            residuals.Where(x => x.Used).Max(x => x.ErrorPixels), chi2, inflation,
            geometry.Parallax, geometry.Baseline, condition, totalIterations, used, residuals, warnings.ToArray());
    }

    public sealed class Instrument
    {
        public Vec3 Center { get; }
        public double DiameterMeters { get; }
        public Vec3 FrontNormal { get; }
        public Instrument(Vec3 center, double diameterMeters, Vec3? frontNormal = null)
        {
            if (!center.IsFinite) throw new ArgumentException("Nonfinite Center.");
            Positive(diameterMeters, nameof(diameterMeters));
            Center = center; DiameterMeters = diameterMeters;
            FrontNormal = (frontNormal ?? Vec3.UnitZ).Normalized();
        }
    }

    public readonly record struct Box(double Left, double Top, double Right, double Bottom)
    {
        public double Width => Right - Left;
        public double Height => Bottom - Top;
        public Vec2 Center => new((Left + Right) / 2, (Top + Bottom) / 2);

        public string ToYolo(int classId, int imageWidth, int imageHeight)
        {
            if (classId < 0 || imageWidth <= 0 || imageHeight <= 0 ||
                !double.IsFinite(Left) || !double.IsFinite(Top) || !double.IsFinite(Right) || !double.IsFinite(Bottom) ||
                Width <= 0 || Height <= 0 || Left < 0 || Top < 0 || Right > imageWidth || Bottom > imageHeight)
                throw new ArgumentException("YOLO Output Requires a Nonempty, Image-Clipped Box and a Nonnegative Class ID.");
            return FormattableString.Invariant($"{classId} {Center.X / imageWidth:F8} {Center.Y / imageHeight:F8} {Width / imageWidth:F8} {Height / imageHeight:F8}");
        }
    }

    public enum Visibility
    {
        FullyInsideImage, PartiallyInsideImage, OutsideImage,
        BehindCamera, BeforeNearPlane, IntersectsNearPlane, BackFacing, EdgeOn
    }

    public sealed record InstrumentProjection(Visibility Status, PointProjection Center,
        Box? FullBounds, Box? ImageBounds)
    {
        public bool IsGeometricallyVisible => Status is Visibility.FullyInsideImage or Visibility.PartiallyInsideImage;
    }

    public static InstrumentProjection ProjectInstrument(Camera camera, Instrument instrument, bool frontFaceOnly = true)
    {
        if (camera is null || instrument is null) throw new ArgumentNullException();
        PointProjection centerProjection = camera.ProjectPoint(instrument.Center);
        InstrumentProjection Result(Visibility state, Box? full = null, Box? clipped = null) =>
            new(state, centerProjection, full, clipped);
        Vec3 normal = instrument.FrontNormal;
        Vec3 helper = Math.Abs(normal.X) < 0.8 ? Vec3.UnitX : Vec3.UnitY;
        Vec3 a = Vec3.Cross(normal, helper).Normalized() * (instrument.DiameterMeters / 2);
        Vec3 b = Vec3.Cross(normal, a);
        Vec3 relative = instrument.Center - camera.Position;
        double z0 = -Vec3.Dot(camera.Back, relative), za = -Vec3.Dot(camera.Back, a), zb = -Vec3.Dot(camera.Back, b);
        double depthRadius = Math.Sqrt(za * za + zb * zb);
        if (z0 + depthRadius <= 0) return Result(Visibility.BehindCamera);
        if (z0 + depthRadius <= camera.NearMeters) return Result(Visibility.BeforeNearPlane);
        if (z0 - depthRadius <= camera.NearMeters) return Result(Visibility.IntersectsNearPlane);
        double facing = Vec3.Dot(normal, -relative);
        if (Math.Abs(facing) <= 1e-10 * relative.Length) return Result(Visibility.EdgeOn);
        if (frontFaceOnly && facing < 0) return Result(Visibility.BackFacing);

        var k = camera.K;
        double u0 = k.Cx * z0 + k.Fx * Vec3.Dot(camera.Right, relative);
        double ua = k.Cx * za + k.Fx * Vec3.Dot(camera.Right, a);
        double ub = k.Cx * zb + k.Fx * Vec3.Dot(camera.Right, b);
        double v0 = k.Cy * z0 - k.Fy * Vec3.Dot(camera.Up, relative);
        double va = k.Cy * za - k.Fy * Vec3.Dot(camera.Up, a);
        double vb = k.Cy * zb - k.Fy * Vec3.Dot(camera.Up, b);
        Vec2 At(double t)
        {
            double c = Math.Cos(t), s = Math.Sin(t), z = z0 + za * c + zb * s;
            return new Vec2((u0 + ua * c + ub * s) / z, (v0 + va * c + vb * s) / z);
        }
        var extrema = new List<double> { 0, Math.PI / 2, Math.PI, 3 * Math.PI / 2 };

        AddTrigRoots(ub * z0 - u0 * zb, u0 * za - ua * z0, ub * za - ua * zb, extrema);
        AddTrigRoots(vb * z0 - v0 * zb, v0 * za - va * z0, vb * za - va * zb, extrema);
        var full = Bounds(extrema.Select(At));
        if (full.Left >= 0 && full.Top >= 0 && full.Right <= k.Width && full.Bottom <= k.Height)
            return Result(Visibility.FullyInsideImage, full, full);
        if (full.Right < 0 || full.Bottom < 0 || full.Left > k.Width || full.Top > k.Height)
            return Result(Visibility.OutsideImage, full);

        var candidates = new List<double>(extrema);
        foreach (double x in new[] { 0.0, (double)k.Width })
            AddTrigRoots(ua - x * za, ub - x * zb, u0 - x * z0, candidates);
        foreach (double y in new[] { 0.0, (double)k.Height })
            AddTrigRoots(va - y * za, vb - y * zb, v0 - y * z0, candidates);
        const double pixelTolerance = 1e-7;
        var points = candidates.Select(At).Where(p => p.X >= -pixelTolerance && p.X <= k.Width + pixelTolerance &&
            p.Y >= -pixelTolerance && p.Y <= k.Height + pixelTolerance).ToList();
        foreach (double x in new[] { 0.0, (double)k.Width })
            foreach (double y in new[] { 0.0, (double)k.Height })
            {
                var pixel = new Vec2(x, y);
                Vec3 ray = camera.PixelRay(pixel);
                double denominator = Vec3.Dot(normal, ray);
                if (Math.Abs(denominator) < 1e-14) continue;
                double distance = Vec3.Dot(normal, relative) / denominator;
                double radius = instrument.DiameterMeters / 2;
                if (distance > 0 && (ray * distance - relative).LengthSquared <= radius * radius * (1 + 1e-12))
                    points.Add(pixel);
            }
        if (points.Count == 0) return Result(Visibility.OutsideImage, full);
        Box clipped = Bounds(points.Select(p => new Vec2(Math.Clamp(p.X, 0, k.Width), Math.Clamp(p.Y, 0, k.Height))));
        if (clipped.Width <= pixelTolerance || clipped.Height <= pixelTolerance)
            return Result(Visibility.OutsideImage, full);
        return Result(Visibility.PartiallyInsideImage, full, clipped);
    }

    private static Box Bounds(IEnumerable<Vec2> points)
    {
        double left = double.PositiveInfinity, top = left, right = double.NegativeInfinity, bottom = right;
        foreach (var p in points)
        {
            CheckPixel(p); left = Math.Min(left, p.X); right = Math.Max(right, p.X);
            top = Math.Min(top, p.Y); bottom = Math.Max(bottom, p.Y);
        }
        return new Box(left, top, right, bottom);
    }

    private static void AddTrigRoots(double a, double b, double c, List<double> roots)
    {
        double scale = Math.Max(Math.Abs(a), Math.Max(Math.Abs(b), Math.Abs(c)));
        if (scale == 0) return;
        a /= scale; b /= scale; c /= scale;
        double amplitude = Math.Sqrt(a * a + b * b);
        if (amplitude <= 1e-15 || Math.Abs(c) > amplitude * (1 + 1e-12)) return;
        double offset = Math.Atan2(b, a), angle = Math.Acos(Math.Clamp(-c / amplitude, -1, 1));
        roots.Add(offset + angle); roots.Add(offset - angle);
    }

    private static bool RaySeed(Observation[] o, Vec3[] rays, int[] used, out Vec3 center)
    {
        Vec3 origin = o[used[0]].Camera.Position;
        var a = new double[3, 3]; Vec3 b = default;
        foreach (int i in used)
        {
            Vec3 d = rays[i], c = o[i].Camera.Position - origin;
            double f = Math.Sqrt(o[i].Camera.K.Fx) * Math.Sqrt(o[i].Camera.K.Fy);
            double weight = f / o[i].SigmaPixels; weight *= weight;
            for (int r = 0; r < 3; ++r)
                for (int s = 0; s < 3; ++s) a[r, s] += weight * ((r == s ? 1 : 0) - d[r] * d[s]);
            b += (c - d * Vec3.Dot(d, c)) * weight;
        }
        if (!TryInverse(a, 1e-12, out var inv, out _)) { center = default; return false; }
        center = origin + Multiply(inv, b);
        return center.IsFinite;
    }

    private static (Vec3 Center, int[] Indices) FindConsensus(Observation[] o, Vec3[] rays,
        TriangulationOptions settings, double threshold)
    {
        Vec3 best = default; int[] inliers = Array.Empty<int>(); double bestCost = double.PositiveInfinity;
        void Score(Vec3 candidate)
        {
            var indices = new List<int>(); double cost = 0;
            for (int i = 0; i < o.Length; ++i)
            {
                double error = NormalizedError(o[i], candidate);
                if (error <= threshold) { indices.Add(i); cost += error * error; }
            }
            if (indices.Count > inliers.Length || (indices.Count == inliers.Length && cost < bestCost))
            { best = candidate; inliers = indices.ToArray(); bestCost = cost; }
        }
        if (RaySeed(o, rays, Enumerable.Range(0, o.Length).ToArray(), out var seed)) Score(seed);
        long pairs = (long)o.Length * (o.Length - 1) / 2;
        if (pairs <= settings.MaxPairHypotheses)
        {
            for (int i = 0; i < o.Length; ++i)
                for (int j = i + 1; j < o.Length; ++j)
                    if (RaySeed(o, rays, new[] { i, j }, out seed)) Score(seed);
        }
        else
        {
            var random = new Random(7193); var seen = new HashSet<long>();
            while (seen.Count < settings.MaxPairHypotheses)
            {
                int i = random.Next(o.Length), j = random.Next(o.Length);
                if (i == j) continue;
                if (i > j) (i, j) = (j, i);
                if (!seen.Add((long)i * o.Length + j)) continue;
                if (RaySeed(o, rays, new[] { i, j }, out seed)) Score(seed);
            }
        }
        RequireConsensus(inliers.Length, o.Length, settings);

        if (RaySeed(o, rays, inliers, out seed) && inliers.All(i => o[i].Camera.ProjectPoint(seed).Pixel.HasValue))
            best = seed;
        return (best, inliers);
    }

    private static void RequireConsensus(int count, int total, TriangulationOptions settings)
    {
        if (count < Math.Max(2, (int)Math.Ceiling(total * settings.MinimumInlierFraction)))
            throw new InvalidOperationException("No Sufficiently Large Consensus. Check Correspondence, Camera Poses and FOV.");
    }

    private static double NormalizedError(Observation o, Vec3 point)
    {
        var p = o.Camera.ProjectPoint(point);
        return p.Pixel is Vec2 pixel ? Distance(pixel, o.Pixel) / o.SigmaPixels : double.PositiveInfinity;
    }

    private static (double Parallax, double Baseline) CheckGeometry(Observation[] o, Vec3[] rays,
        int[] used, TriangulationOptions settings)
    {
        double baseline = 0, parallax = 0;
        for (int i = 0; i < used.Length; ++i)
            for (int j = i + 1; j < used.Length; ++j)
            {
                int a = used[i], b = used[j];
                baseline = Math.Max(baseline, (o[a].Camera.Position - o[b].Camera.Position).Length);
                parallax = Math.Max(parallax, Math.Atan2(Vec3.Cross(rays[a], rays[b]).Length,
                    Math.Abs(Vec3.Dot(rays[a], rays[b]))) * 180 / Math.PI);
            }
        if (baseline < settings.MinimumBaselineMeters)
            throw new InvalidOperationException("No Translation Baseline. Rotating the Camera in Place Cannot Determine Depth.");
        if (parallax < settings.MinimumParallaxDegrees)
            throw new InvalidOperationException("Insufficient Parallax. Translate the Camera Laterally or Vertically.");
        return (parallax, baseline);
    }

    private static (Vec3 Center, int Iterations) Refine(Observation[] o, int[] used, Vec3 center, int maxIterations)
    {
        double lambda = 1e-4;
        for (int iteration = 0; iteration < maxIterations; ++iteration)
        {
            if (!Evaluate(o, used, center, out double cost, out var h, out Vec3 g))
                throw new InvalidOperationException("Triangulated Point is at/behind a Camera Near Plane. Check Pose Signs/Correspondence.");
            double gradient = Math.Max(Math.Abs(g.X) / Math.Sqrt(h[0, 0]),
                Math.Max(Math.Abs(g.Y) / Math.Sqrt(h[1, 1]), Math.Abs(g.Z) / Math.Sqrt(h[2, 2])));
            if (gradient <= 1e-8 * Math.Max(1, Math.Sqrt(cost))) return (center, iteration);
            bool accepted = false;
            for (int attempt = 0; attempt < 24; ++attempt)
            {
                var damped = (double[,])h.Clone();
                for (int j = 0; j < 3; ++j) damped[j, j] += lambda * Math.Max(h[j, j], 1e-20);
                if (!TryInverse(damped, 1e-15, out var inv, out _)) { lambda *= 10; continue; }
                Vec3 step = -Multiply(inv, g), candidate = center + step;
                if (candidate.IsFinite && Evaluate(o, used, candidate, out double newCost, out _, out _) && newCost < cost)
                {
                    center = candidate; accepted = true; lambda = Math.Max(1e-12, lambda / 3);
                    double sceneScale = Math.Max(1, (center - o[used[0]].Camera.Position).Length);
                    if (step.Length <= 1e-10 * sceneScale || cost - newCost <= 1e-12 * Math.Max(1, cost))
                        return (center, iteration + 1);
                    break;
                }
                lambda *= 10;
            }
            if (!accepted) throw new InvalidOperationException("Reprojection Optimization Stalled: Inspect Camera Calibration and Annotations.");
        }
        throw new InvalidOperationException("Reprojection Optimization did not Converge within MaxIterations.");
    }

    private static bool Evaluate(Observation[] o, int[] used, Vec3 point,
        out double cost, out double[,] h, out Vec3 gradient)
    {
        cost = 0; h = new double[3, 3]; gradient = default;
        foreach (int index in used)
        {
            var item = o[index]; var cam = item.Camera; Vec3 q = point - cam.Position;
            double x = Vec3.Dot(cam.Right, q), y = Vec3.Dot(cam.Up, q), depth = -Vec3.Dot(cam.Back, q);
            if (depth <= cam.NearMeters) return false;
            double inverseSigma = 1 / item.SigmaPixels;
            double ru = (cam.K.Cx + cam.K.Fx * x / depth - item.Pixel.X) * inverseSigma;
            double rv = (cam.K.Cy - cam.K.Fy * y / depth - item.Pixel.Y) * inverseSigma;
            Vec3 ju = (cam.Right + cam.Back * (x / depth)) * (cam.K.Fx / depth * inverseSigma);
            Vec3 jv = (cam.Up + cam.Back * (y / depth)) * (-cam.K.Fy / depth * inverseSigma);
            cost += ru * ru + rv * rv;
            gradient += ju * ru + jv * rv;
            for (int r = 0; r < 3; ++r)
                for (int s = 0; s < 3; ++s) h[r, s] += ju[r] * ju[s] + jv[r] * jv[s];
        }
        return double.IsFinite(cost) && gradient.IsFinite;
    }

    private static bool TryInverse(double[,] matrix, double minimumEigenRatio, out double[,] inverse, out double condition)
    {
        inverse = new double[3, 3]; condition = double.PositiveInfinity;
        double scale = 0;
        foreach (double x in matrix) { if (!double.IsFinite(x)) return false; scale = Math.Max(scale, Math.Abs(x)); }
        if (scale == 0) return false;
        var a = new double[3, 3]; var v = new double[3, 3];
        for (int i = 0; i < 3; ++i)
        { v[i, i] = 1; for (int j = 0; j < 3; ++j) a[i, j] = matrix[i, j] / scale; }
        for (int sweep = 0; sweep < 50; ++sweep)
        {
            int p = 0, q = 1;
            if (Math.Abs(a[0, 2]) > Math.Abs(a[p, q])) { p = 0; q = 2; }
            if (Math.Abs(a[1, 2]) > Math.Abs(a[p, q])) { p = 1; q = 2; }
            if (Math.Abs(a[p, q]) < 1e-16) break;
            double angle = 0.5 * Math.Atan2(2 * a[p, q], a[q, q] - a[p, p]);
            double c = Math.Cos(angle), s = Math.Sin(angle), app = a[p, p], aqq = a[q, q], apq = a[p, q];
            for (int k = 0; k < 3; ++k)
            {
                if (k != p && k != q)
                {
                    double akp = a[k, p], akq = a[k, q];
                    a[k, p] = a[p, k] = c * akp - s * akq;
                    a[k, q] = a[q, k] = s * akp + c * akq;
                }
                double vkp = v[k, p], vkq = v[k, q];
                v[k, p] = c * vkp - s * vkq; v[k, q] = s * vkp + c * vkq;
            }
            a[p, p] = c * c * app - 2 * s * c * apq + s * s * aqq;
            a[q, q] = s * s * app + 2 * s * c * apq + c * c * aqq;
            a[p, q] = a[q, p] = 0;
        }
        double min = Math.Min(a[0, 0], Math.Min(a[1, 1], a[2, 2]));
        double max = Math.Max(a[0, 0], Math.Max(a[1, 1], a[2, 2]));
        if (min <= 0 || min / max < minimumEigenRatio) return false;
        condition = max / min;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                for (int k = 0; k < 3; ++k) inverse[i, j] += v[i, k] * v[j, k] / a[k, k] / scale;
        return true;
    }

    private static Vec3 Multiply(double[,] a, Vec3 b) => new(
        a[0, 0] * b.X + a[0, 1] * b.Y + a[0, 2] * b.Z,
        a[1, 0] * b.X + a[1, 1] * b.Y + a[1, 2] * b.Z,
        a[2, 0] * b.X + a[2, 1] * b.Y + a[2, 2] * b.Z);
    private static void Validate(TriangulationOptions o)
    {
        if (o.OutlierThresholdSigma is double t) Positive(t, nameof(o.OutlierThresholdSigma));
        if (!double.IsFinite(o.MinimumInlierFraction) || o.MinimumInlierFraction <= 0 || o.MinimumInlierFraction > 1 ||
            o.MaxPairHypotheses < 1 || o.MaxIterations < 1) throw new ArgumentException("Invalid Triangulation Options.");
        Positive(o.MinimumBaselineMeters, nameof(o.MinimumBaselineMeters));
        Positive(o.MinimumParallaxDegrees, nameof(o.MinimumParallaxDegrees));
        if (o.MinimumParallaxDegrees >= 90) throw new ArgumentOutOfRangeException(nameof(o.MinimumParallaxDegrees));
        Positive(o.MaximumConditionNumber, nameof(o.MaximumConditionNumber));
        if (o.MaximumConditionNumber <= 1 || o.MaximumConditionNumber > 1e12)
            throw new ArgumentOutOfRangeException(nameof(o.MaximumConditionNumber), "Use a Value in (1,1e12].");
    }
    private static double Rad(double degrees) => degrees * Math.PI / 180;
    private static double Distance(Vec2 a, Vec2 b) => Math.Sqrt((a.X - b.X) * (a.X - b.X) + (a.Y - b.Y) * (a.Y - b.Y));
    private static bool InViewport(Vec2 p, Intrinsics k) => p.X >= 0 && p.X < k.Width && p.Y >= 0 && p.Y < k.Height;
    private static void CheckPixel(Vec2 p) { Finite(p.X, "Pixel.X"); Finite(p.Y, "Pixel.Y"); }
    private static void Finite(double x, string name) { if (!double.IsFinite(x)) throw new ArgumentOutOfRangeException(name); }
    private static void Positive(double x, string name) { if (!double.IsFinite(x) || x <= 0) throw new ArgumentOutOfRangeException(name); }
}
