using System.Text;

using MachSys.FlightSimulator.XPlane;

using static CockpitGeometry.InstrumentGeometry;

namespace MachineLearning.SampleImageCollector
{
    internal class Program
    {
        private static string SCREEN_SHOTS_PATH = @"D:\Games\X-Plane\Output\Screenshots";
        private static string TARGET_PATH = @"D:\WorkSpace\Output";
        private static int IMAGE_WIDTH = 1280;
        private static int IMAGE_HEIGHT = 720;
        private static float FIELD_OF_VIEW = 45;

        private static Vec3 AttitudeIndicatorCenter = new Vec3(-0.248487, 0.205788, -0.528957);
        private static Vec3 AirspeedIndicatorCenter = new Vec3(-0.336037, 0.200979, -0.528957);
        private static Vec3 AltimeterCenter = new Vec3(-0.161431, 0.204605, -0.528957);
        private static Vec3 HeadingIndicatorCenter = new Vec3(-0.249274, 0.110890, -0.528957);
        private static Vec3 TurnCoordinatorCenter = new Vec3(-0.335465, 0.109573, -0.528957);
        private static Vec3 VerticalSpeedIndicatorCenter = new Vec3(-0.161431, 0.111146, -0.528957);

        private static double InstrumentDiameter = 0.08;

        static void Main(string[] args)
        {
            const float DeltaX = 0.15f;
            const float DeltaY = 0.08f;
            const float DeltaZ = 0.15f;

            const float DeltaHeading = 30;
            const float DeltaPitch = 20;
            const float DeltaRoll = 10;

            SystemControl system = new SystemControl();
            system.BindToSimulator();

            AircraftControl aircraft = new AircraftControl();
            aircraft.BindToSimulator();

            PilotControl pilot = new PilotControl();
            pilot.BindToSimulator();

            InstrumentControl instrument = new InstrumentControl();
            instrument.BindToSimulator();

            system.UseSystemTime = false;
            system.DaysOfYearGMT = 79; // Equal Day and Night
            system.SimulationPhysicsEnabled = false;

            pilot.FieldOfView = FIELD_OF_VIEW;

            instrument.NAV1NeedlesOverride = true;
            instrument.NAV2NeedlesOverride = true;
            instrument.ADFNeedlesOverride = true;

            double originX = aircraft.PositionLocalX;
            double originY = aircraft.PositionLocalY;
            double originZ = aircraft.PositionLocalZ;

            Thread.Sleep(10000);

            StreamWriter writer = new StreamWriter(@"D:\WorkSpace\Dataset.dat", true);
            writer.AutoFlush = true;

            int secondsOfDay = (int)system.SecondsOfDayGMT;

            int idx = 0;

            while (idx < 10000)
            {
                // Random Pilot Perspective
                #region Place the Camera
                double headX, headY, headZ;
                double heading, pitch, roll;
                double fov = FIELD_OF_VIEW;

                if (Random.Shared.Next() % 2 == 0)
                {
                    headX = -0.24384f;
                    headY = 0.36881f;
                    headZ = 0.18288f;
                    heading = 0;
                    pitch = -18;
                    roll = 0;
                }
                else
                {
                    headX = 0.24384f;
                    headY = 0.36881f;
                    headZ = 0.18288f;
                    heading = 330;
                    pitch = -15;
                    roll = 0;
                }

                headX += Random.Shared.NextDouble() * 2 * DeltaX - DeltaX;
                headY += Random.Shared.NextDouble() * 2 * DeltaY - DeltaY;
                headZ += Random.Shared.NextDouble() * 2 * DeltaZ - DeltaZ;
                heading += Random.Shared.NextDouble() * 2 * DeltaHeading - DeltaHeading;
                pitch += Random.Shared.NextDouble() * 2 * DeltaPitch - DeltaPitch;
                roll += Random.Shared.NextDouble() * 2 * DeltaRoll - DeltaRoll;

                int imageWidth = IMAGE_WIDTH;
                int imageHeight = IMAGE_HEIGHT;

                StringBuilder sb = new StringBuilder();

                bool WriteAnnotation(string tagName, Vec3 instrumentCenter, double instrumentDiameter)
                {
                    InstrumentProjection projectionResult = CalculateProjection(
                       instrumentCenter, instrumentDiameter,
                       headX, headY, headZ, heading, pitch, roll,
                       fov, imageWidth, imageHeight);

                    if (projectionResult.Status != Visibility.FullyInsideImage)
                        return false;

                    if (projectionResult.Center.Pixel == null ||
                        projectionResult.ImageBounds == null)
                        return false;

                    var center = projectionResult.Center.Pixel!.Value;
                    var box = projectionResult.ImageBounds!.Value;

                    sb.AppendFormat("\t{0}\t{1}\t{2}\t{3}\t{4}\t{5}\t{6}",
                        tagName, center.X, center.Y,
                        box.Left, box.Top, box.Width, box.Height);

                    sb.AppendLine();

                    return true;
                }

                if (WriteAnnotation("ATT", AttitudeIndicatorCenter, InstrumentDiameter) == false ||
                    WriteAnnotation("ASI", AirspeedIndicatorCenter, InstrumentDiameter) == false ||
                    WriteAnnotation("ALT", AltimeterCenter, InstrumentDiameter) == false ||
                    WriteAnnotation("HDG", HeadingIndicatorCenter, InstrumentDiameter) == false ||
                    WriteAnnotation("TC", TurnCoordinatorCenter, InstrumentDiameter) == false ||
                    WriteAnnotation("VSI", VerticalSpeedIndicatorCenter, InstrumentDiameter) == false)
                    continue;

                pilot.HeadX = (float)headX;
                pilot.HeadY = (float)headY;
                pilot.HeadZ = (float)headZ;
                pilot.HeadHeading = (float)heading;
                pilot.HeadPitch = (float)pitch;
                pilot.HeadRoll = (float)roll;
                #endregion Place the Camera

                // Random Time
                double hours = (double)secondsOfDay / 3600;
                int deltaSeconds;
                if (hours >= 5.5 && hours <= 6.5 || hours >= 17.5 && hours <= 18.5)
                    deltaSeconds = Random.Shared.Next(60 * 2, 60 * 8);
                else
                    deltaSeconds = Random.Shared.Next(10 * 60, 20 * 60);
                secondsOfDay = (secondsOfDay + deltaSeconds) % (60 * 60 * 24);
                system.SecondsOfDayGMT = secondsOfDay;

                // Random Position and Orientation
                bool toMove = Random.Shared.NextDouble() < 0.03;

                if (toMove)
                {
                    aircraft.PositionLocalX = originX + Random.Shared.Next(100000);
                    aircraft.PositionLocalY = originY + Random.Shared.Next(1000, 3000);
                    aircraft.PositionLocalZ = originZ + Random.Shared.Next(100000);

                    aircraft.TrueHeading = Random.Shared.Next(360);
                    aircraft.Pitch = (float)(Random.Shared.NextDouble() * 160 - 80);
                    aircraft.Roll = (float)(Random.Shared.NextDouble() * 160 - 80);
                }

                // Random Instrument Readings
                instrument.AirspeedCalibratedPilot = Random.Shared.Next() % 120 + 40;

                instrument.TurnCoordinatorRollPilot = (float)(Random.Shared.NextDouble() * 40 - 20);
                instrument.TurnCoordinatorSlip = (float)(Random.Shared.NextDouble() * 20 - 10);

                instrument.AttitudePitchVacuumPilot = (float)(Random.Shared.NextDouble() * 60 - 15);
                instrument.AttitudeRollVacuumPilot = (float)(Random.Shared.NextDouble() * 120 - 60);

                instrument.HeadingVacuumPilot = (float)(Random.Shared.NextDouble() * 360);
                instrument.HeadingDGDrift = (float)(Random.Shared.NextDouble() * 30 - 15);
                instrument.HeadingBugPilot = (float)(Random.Shared.NextDouble() * 360);

                instrument.AltimeterReadingPilot = Random.Shared.Next(14000);
                instrument.AltimeterBarometerSettingPilot = (float)(Random.Shared.NextDouble() * 3 + 28);

                instrument.VerticalSpeedPilot = Random.Shared.Next(4000) - 2000;

                instrument.NAV1CDIDeflectionPilot = (float)(Random.Shared.NextDouble() * 5 - 2.5);
                instrument.NAV1OBSDegreePilot = (float)(Random.Shared.NextDouble() * 360);
                instrument.NAV1GSDeflectionPilot = (float)(Random.Shared.NextDouble() * 5 - 2.5);

                instrument.NAV2CDIDeflectionCopilot = (float)(Random.Shared.NextDouble() * 5 - 2.5);
                instrument.NAV2OBSDegreeCopilot = (float)(Random.Shared.NextDouble() * 360);

                instrument.ADFReletiveBearingPilot = (float)(Random.Shared.NextDouble() * 360);
                instrument.ADFCardHeadingPilot = (float)(Random.Shared.NextDouble() * 360);

                int milliToSleep = toMove ? 15000 : 2000;
                Thread.Sleep(milliToSleep);

                system.TakeScreenShot();

                while (true)
                {
                    Thread.Sleep(100);

                    string[] files = Directory.GetFiles(SCREEN_SHOTS_PATH, "*.png");

                    if (files.Length == 0)
                        continue;
                    else if (files.Length > 1)
                    {
                        foreach (var toDel in files)
                            File.Delete(toDel);

                        Console.Error.WriteLine("Multiple Files.");
                        break;
                    }

                    var file = files.Single();

                    try
                    {
                        using (new FileStream(file, FileMode.Open, FileAccess.Read, FileShare.None))
                        {
                        }

                        int fileNo = idx + 1;
                        string filename = string.Format("{0}.png", fileNo);
                        string path = Path.Combine(TARGET_PATH, filename);

                        File.Move(file, path, true);

                        writer.WriteLine("{0}\t{1}\t{2}\t{3}\t{4}\t{5}\t{6}\t{7}\t{8}\t{9}",
                             filename,
                             headX, headY, headZ, heading, pitch, roll,
                             fov, imageWidth, imageHeight);
                        writer.Write(sb.ToString());

                        idx++;

                        Console.WriteLine("SUCCESS: #{0} Captured.", idx);

                        break;
                    }
                    catch (IOException)
                    {
                        // File not ready; retry
                    }
                }
            }

            writer.Close();
        }

        static InstrumentProjection CalculateProjection(
            Vec3 instrumentCenter, double diameter,
            double cameraX, double cameraY, double cameraZ,
            double heading, double pitch, double roll,
            double fov, int imageWidth, int imageHeight)
        {
            var intrinsics = Intrinsics.FromFov(
                imageWidth,
                imageHeight,
                fov,
                FovAxis.Horizontal);

            var camera = Camera.FromHeadingPitchRoll(
                new Vec3(cameraX, cameraY, cameraZ),
                heading,
                pitch,
                roll,
                intrinsics);

            var instrument = new Instrument(
                instrumentCenter,
                diameterMeters: diameter);

            return ProjectInstrument(camera, instrument);
        }

        static void InstrumentPositioning()
        {
            StreamReader reader = new StreamReader(@"D:\WorkSpace\Input.dat");
            StreamWriter writer = new StreamWriter(@"D:\WorkSpace\Output\Validation\Annotation.dat");

            while (reader.EndOfStream == false)
            {
                string[] parts = reader.ReadLine()!.Split('\t');

                string filename = parts[0];
                double headX = double.Parse(parts[1]);
                double headY = double.Parse(parts[2]);
                double headZ = double.Parse(parts[3]);
                double heading = double.Parse(parts[4]);
                double pitch = double.Parse(parts[5]);
                double roll = double.Parse(parts[6]);
                double fov = double.Parse(parts[7]);
                int imageWidth = int.Parse(parts[8]);
                int imageHeight = int.Parse(parts[9]);

                writer.WriteLine("{0}\t{1}\t{2}\t{3}\t{4}\t{5}\t{6}\t{7}\t{8}\t{9}",
                      filename,
                      headX, headY, headZ, heading, pitch, roll,
                      fov, imageWidth, imageHeight);

                void WriteAnnotation(string tagName, Vec3 instrumentCenter, double instrumentDiameter)
                {
                    InstrumentProjection projectionResult = CalculateProjection(
                       instrumentCenter, instrumentDiameter,
                       headX, headY, headZ, heading, pitch, roll,
                       fov, imageWidth, imageHeight);

                    if (projectionResult.Center.Pixel == null ||
                        projectionResult.ImageBounds == null)
                        return;

                    var center = projectionResult.Center.Pixel!.Value;
                    var box = projectionResult.ImageBounds!.Value;

                    writer.WriteLine("\t{0}\t{1}\t{2}\t{3}\t{4}\t{5}\t{6}",
                        tagName, center.X, center.Y,
                        box.Left, box.Top, box.Width, box.Height);
                }

                WriteAnnotation("ATT", AttitudeIndicatorCenter, InstrumentDiameter);
                WriteAnnotation("ASI", AirspeedIndicatorCenter, InstrumentDiameter);
                WriteAnnotation("ALT", AltimeterCenter, InstrumentDiameter);
                WriteAnnotation("HDG", HeadingIndicatorCenter, InstrumentDiameter);
                WriteAnnotation("TC", TurnCoordinatorCenter, InstrumentDiameter);
                WriteAnnotation("VSI", VerticalSpeedIndicatorCenter, InstrumentDiameter);
            }

            writer.Close();
            reader.Close();
        }

        static void TestProjection()
        {
            SystemControl system = new SystemControl();
            system.BindToSimulator();

            PilotControl pilot = new PilotControl();
            pilot.BindToSimulator();

            pilot.FieldOfView = 45;

            int cnt = 0;

            StreamWriter writer = new StreamWriter(@"D:\WorkSpace\Output.dat");
            writer.AutoFlush = true;

            while (Console.ReadKey().Key == ConsoleKey.Enter)
            {
                float headX = pilot.HeadX;
                float headY = pilot.HeadY;
                float headZ = pilot.HeadZ;
                float headHeading = pilot.HeadHeading;
                float headPitch = pilot.HeadPitch;
                float headRoll = pilot.HeadRoll;
                float fieldOfView = pilot.FieldOfView;

                InstrumentProjection projectionResult = CalculateProjection(
                    AltimeterCenter, InstrumentDiameter,
                    headX, headY, headZ, headHeading, headPitch, headRoll,
                    fieldOfView, IMAGE_WIDTH, IMAGE_HEIGHT);

                if (projectionResult.Status != Visibility.FullyInsideImage)
                    continue;

                system.TakeScreenShot();

                Thread.Sleep(5000);

                string[] files = Directory.GetFiles(SCREEN_SHOTS_PATH, "*.png");

                if (files.Length != 1)
                {
                    Console.WriteLine("Take Snapshot Failed.");

                    foreach (string file in files)
                        File.Delete(file);
                }
                else
                {
                    string file = files[0];
                    string filename = string.Format("{0}.png", ++cnt);
                    string newFile = Path.Combine(TARGET_PATH, filename);
                    File.Move(file, newFile);

                    var center = projectionResult.Center.Pixel!.Value;
                    var box = projectionResult.ImageBounds!.Value;

                    writer.WriteLine("{0}\t{1}\t{2}\t{3}\t{4}\t{5}\t{6}\t{7}\t{8}\t{9}\t{10}\t{11}\t{12}\t{13}\t{14}\t{15}",
                        filename,
                        headX, headY, headZ, headHeading, headPitch, headRoll,
                        fieldOfView, IMAGE_WIDTH, IMAGE_HEIGHT,
                        center.X, center.Y,
                        box.Left, box.Top, box.Width, box.Height);
                }
            }

            writer.Close();
        }

        static void CalculateByTriangulate()
        {
            StreamReader reader = new StreamReader(@"D:\WorkSpace\Data.dat");

            var observations = new List<Observation>();

            while (reader.EndOfStream == false)
            {
                string[] parts = reader.ReadLine()!.Split('\t');

                double headX = double.Parse(parts[1]);
                double headY = double.Parse(parts[2]);
                double headZ = double.Parse(parts[3]);
                double heading = double.Parse(parts[4]);
                double pitch = double.Parse(parts[5]);
                double roll = double.Parse(parts[6]);
                double fov = double.Parse(parts[7]);
                int imageWidth = int.Parse(parts[8]);
                int imageHeight = int.Parse(parts[9]);
                double instrumentX = double.Parse(parts[10]);
                double instrumentY = double.Parse(parts[11]);

                var intrinsics = Intrinsics.FromFov(
                    imageWidth,
                    imageHeight,
                    fov,
                    FovAxis.Horizontal);

                var camera = Camera.FromHeadingPitchRoll(
                    new Vec3(headX, headY, headZ),
                    heading,
                    pitch,
                    roll,
                    intrinsics);

                observations.Add(new Observation(
                    camera,
                    new Vec2(instrumentX, instrumentY),
                    SigmaPixels: 1.0));
            }

            var fit = Triangulate(observations);

            Console.WriteLine(
                $"Center (meters): X={fit.CenterMeters.X:F6}, " +
                $"Y={fit.CenterMeters.Y:F6}, Z={fit.CenterMeters.Z:F6}");

            Console.WriteLine(
                $"Reprojection RMS: {fit.RmsReprojectionPixels:F3} pixels");

            Console.WriteLine(
                $"XYZ standard deviation (meters): {fit.StandardDeviationMeters}");

            foreach (string warning in fit.Warnings)
                Console.WriteLine($"Warning: {warning}");
        }

        static void MakeTriangulateObservationData()
        {
            SystemControl system = new SystemControl();
            system.BindToSimulator();

            PilotControl pilot = new PilotControl();
            pilot.BindToSimulator();

            pilot.FieldOfView = 35;

            int cnt = 0;

            StreamWriter writer = new StreamWriter(@"D:\WorkSpace\Output.dat");
            writer.AutoFlush = true;

            while (Console.ReadKey().Key == ConsoleKey.Enter)
            {
                float headX = pilot.HeadX;
                float headY = pilot.HeadY;
                float headZ = pilot.HeadZ;
                float headHeading = pilot.HeadHeading;
                float headPitch = pilot.HeadPitch;
                float headRoll = pilot.HeadRoll;
                float fieldOfView = pilot.FieldOfView;

                system.TakeScreenShot();

                Thread.Sleep(5000);

                string[] files = Directory.GetFiles(SCREEN_SHOTS_PATH, "*.png");

                if (files.Length != 1)
                {
                    Console.WriteLine("Take Snapshot Failed.");

                    foreach (string file in files)
                        File.Delete(file);
                }
                else
                {
                    string file = files[0];
                    string filename = string.Format("{0}.png", ++cnt);
                    string newFile = Path.Combine(TARGET_PATH, filename);
                    File.Move(file, newFile);

                    writer.WriteLine("{0}\t{1}\t{2}\t{3}\t{4}\t{5}\t{6}\t{7}\t{8}\t{9}",
                        filename,
                        headX, headY, headZ, headHeading, headPitch, headRoll,
                        fieldOfView, IMAGE_WIDTH, IMAGE_HEIGHT);
                }

            }

            writer.Close();
        }
    }
}
