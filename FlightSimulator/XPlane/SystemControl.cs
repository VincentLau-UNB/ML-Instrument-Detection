namespace MachSys.FlightSimulator.XPlane
{
    public class SystemControl : WebAPIClient
    {
        private const string SCREEN_SHOT = @"sim/operation/screenshot";
        private const string TOGGLE_FPS = @"sim/operation/show_fps";

        private const string USE_SYSTEM_TIME = @"sim/time/use_system_time";
        private const string GMT_DAYS = @"sim/time/zulu_date_days";
        private const string GMT_SECONDS = @"sim/time/zulu_time_sec";
        private const string SIM_SPEED = @"sim/time/sim_speed";

        private const string SIMULATION_PHYSICS = @"sim/operation/override/override_planepath";

        public override void BindToSimulator()
        {
            BindCommandDefinition(SCREEN_SHOT);
            BindCommandDefinition(TOGGLE_FPS);

            BindDataRefDefinition(USE_SYSTEM_TIME);
            BindDataRefDefinition(GMT_DAYS);
            BindDataRefDefinition(GMT_SECONDS);
            BindDataRefDefinition(SIM_SPEED);

            BindDataRefDefinition(SIMULATION_PHYSICS);
        }

        public void TakeScreenShot()
            => TriggerCacheCommand(SCREEN_SHOT);

        public void ToggleFPS()
            => TriggerCacheCommand(TOGGLE_FPS);

        public bool UseSystemTime
        {
            get => IntegerToBoolean(ReadCacheDataRefSingle<int>(USE_SYSTEM_TIME));
            set => WriteCacheDataRefSingle<int>(USE_SYSTEM_TIME, BooleanToInteger(value));
        }

        public int DaysOfYearGMT
        {
            get => ReadCacheDataRefSingle<int>(GMT_DAYS);
            set => WriteCacheDataRefSingle<int>(GMT_DAYS, value);
        }

        public float SecondsOfDayGMT
        {
            get => ReadCacheDataRefSingle<float>(GMT_SECONDS);
            set => WriteCacheDataRefSingle<float>(GMT_SECONDS, value);
        }

        public int SimulationSpeed
        {
            get => ReadCacheDataRefSingle<int>(SIM_SPEED);
            set => WriteCacheDataRefSingle<int>(SIM_SPEED, value);
        }

        public void PauseSimulation() => SimulationSpeed = 0;
        public void ResumeSimulation(int speedRatio = 1) => SimulationSpeed = speedRatio;

        public bool SimulationPhysicsEnabled
        {
            get => !IntegerToBoolean(ReadCacheDataRefList<int>(SIMULATION_PHYSICS).First());
            set
            {
                int[] data = new int[20];
                data[0] = BooleanToInteger(!value);
                WriteCacheDataRefList<int>(SIMULATION_PHYSICS, data);
            }
        }
    }
}
