namespace MachSys.FlightSimulator.XPlane
{
    public class PilotControl : WebAPIClient
    {
        private const string PILOT_HEAD_X = @"sim/graphics/view/pilots_head_x";
        private const string PILOT_HEAD_Y = @"sim/graphics/view/pilots_head_y";
        private const string PILOT_HEAD_Z = @"sim/graphics/view/pilots_head_z";

        private const string PILOT_HEAD_HEADING = @"sim/graphics/view/pilots_head_psi";
        private const string PILOT_HEAD_PITCH = @"sim/graphics/view/pilots_head_the";
        private const string PILOT_HEAD_ROLL = @"sim/graphics/view/pilots_head_phi";

        private const string FIELD_OF_VIEW = @"sim/graphics/view/field_of_view_deg";

        public override void BindToSimulator()
        {
            BindDataRefDefinition(PILOT_HEAD_X);
            BindDataRefDefinition(PILOT_HEAD_Y);
            BindDataRefDefinition(PILOT_HEAD_Z);

            BindDataRefDefinition(PILOT_HEAD_HEADING);
            BindDataRefDefinition(PILOT_HEAD_PITCH);
            BindDataRefDefinition(PILOT_HEAD_ROLL);

            BindDataRefDefinition(FIELD_OF_VIEW);
        }

        public float HeadX
        {
            get => ReadCacheDataRefSingle<float>(PILOT_HEAD_X);
            set => WriteCacheDataRefSingle<float>(PILOT_HEAD_X, value);
        }

        public float HeadY
        {
            get => ReadCacheDataRefSingle<float>(PILOT_HEAD_Y);
            set => WriteCacheDataRefSingle<float>(PILOT_HEAD_Y, value);
        }

        public float HeadZ
        {
            get => ReadCacheDataRefSingle<float>(PILOT_HEAD_Z);
            set => WriteCacheDataRefSingle<float>(PILOT_HEAD_Z, value);
        }

        public float HeadHeading
        {
            get => ReadCacheDataRefSingle<float>(PILOT_HEAD_HEADING);
            set => WriteCacheDataRefSingle<float>(PILOT_HEAD_HEADING, value);
        }

        public float HeadPitch
        {
            get => ReadCacheDataRefSingle<float>(PILOT_HEAD_PITCH);
            set => WriteCacheDataRefSingle<float>(PILOT_HEAD_PITCH, value);
        }

        public float HeadRoll
        {
            get => ReadCacheDataRefSingle<float>(PILOT_HEAD_ROLL);
            set => WriteCacheDataRefSingle<float>(PILOT_HEAD_ROLL, value);
        }

        public float FieldOfView
        {
            get => ReadCacheDataRefSingle<float>(FIELD_OF_VIEW);
            set => WriteCacheDataRefSingle<float>(FIELD_OF_VIEW, value);
        }
    }
}
