namespace MachSys.FlightSimulator.XPlane
{
    public class AircraftControl : WebAPIClient
    {
        private const string AC_POS_LAT = @"sim/flightmodel/position/latitude";
        private const string AC_POS_LON = @"sim/flightmodel/position/longitude";
        private const string AC_POS_AMSL = @"sim/flightmodel/position/elevation";

        private const string AC_LOCAL_X = @"sim/flightmodel/position/local_x";
        private const string AC_LOCAL_Y = @"sim/flightmodel/position/local_y";
        private const string AC_LOCAL_Z = @"sim/flightmodel/position/local_z";

        private const string AC_HEADING_TRUE = @"sim/flightmodel/position/psi";
        private const string AC_PITCH = @"sim/flightmodel/position/theta";
        private const string AC_ROLL = @"sim/flightmodel/position/phi";
        private const string AC_IAS = @"sim/flightmodel/position/indicated_airspeed";

        public override void BindToSimulator()
        {
            BindDataRefDefinition(AC_POS_LAT);
            BindDataRefDefinition(AC_POS_LON);
            BindDataRefDefinition(AC_POS_AMSL);

            BindDataRefDefinition(AC_LOCAL_X);
            BindDataRefDefinition(AC_LOCAL_Y);
            BindDataRefDefinition(AC_LOCAL_Z);

            BindDataRefDefinition(AC_HEADING_TRUE);
            BindDataRefDefinition(AC_PITCH);
            BindDataRefDefinition(AC_ROLL);
            BindDataRefDefinition(AC_IAS);
        }

        public double PositionLatitude => ReadCacheDataRefSingle<double>(AC_POS_LAT);
        public double PositionLongitude => ReadCacheDataRefSingle<double>(AC_POS_LON);
        public double PositionAMSL => ReadCacheDataRefSingle<double>(AC_POS_AMSL);

        public double PositionLocalX
        {
            get => ReadCacheDataRefSingle<double>(AC_LOCAL_X);
            set => WriteCacheDataRefSingle<double>(AC_LOCAL_X, value);
        }

        public double PositionLocalY
        {
            get => ReadCacheDataRefSingle<double>(AC_LOCAL_Y);
            set => WriteCacheDataRefSingle<double>(AC_LOCAL_Y, value);
        }

        public double PositionLocalZ
        {
            get => ReadCacheDataRefSingle<double>(AC_LOCAL_Z);
            set => WriteCacheDataRefSingle<double>(AC_LOCAL_Z, value);
        }

        public float TrueHeading
        {
            get => ReadCacheDataRefSingle<float>(AC_HEADING_TRUE);
            set => WriteCacheDataRefSingle<float>(AC_HEADING_TRUE, value);
        }

        public float Pitch
        {
            get => ReadCacheDataRefSingle<float>(AC_PITCH);
            set => WriteCacheDataRefSingle<float>(AC_PITCH, value);
        }

        public float Roll
        {
            get => ReadCacheDataRefSingle<float>(AC_ROLL);
            set => WriteCacheDataRefSingle<float>(AC_ROLL, value);
        }

        public float IndicatedAirspeed
        {
            get => ReadCacheDataRefSingle<float>(AC_IAS);
            set => WriteCacheDataRefSingle<float>(AC_IAS, value);
        }
    }
}
