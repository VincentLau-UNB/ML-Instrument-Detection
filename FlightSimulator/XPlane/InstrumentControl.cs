namespace MachSys.FlightSimulator.XPlane
{
    public class InstrumentControl : WebAPIClient
    {
        // Attitude Indicator
        private const string ATT_PITCH_VACUUM_PILOT = @"sim/cockpit2/gauges/indicators/pitch_vacuum_deg_pilot";
        private const string ATT_ROLL_VACUUM_PILOT = @"sim/cockpit2/gauges/indicators/roll_vacuum_deg_pilot";

        // Airspeed Indicator
        private const string ASI_CAS_PILOT = @"sim/cockpit2/gauges/indicators/calibrated_airspeed_kts_pilot";

        // Altimeter
        private const string ALT_READING_PILOT = @"sim/cockpit2/gauges/indicators/altitude_ft_pilot";
        private const string ALT_BARO_SETTING_PILOT = @"sim/cockpit2/gauges/actuators/barometer_setting_in_hg_pilot";

        // Heading Indicator
        private const string HDG_READING_VACUUM_PILOT = @"sim/cockpit2/gauges/indicators/heading_vacuum_deg_mag_pilot";
        private const string HDG_DG_DRIFT = @"sim/cockpit/gyros/dg_drift_vac_deg";
        private const string HDG_HEADING_BUG_PILOT = @"sim/cockpit2/autopilot/heading_dial_deg_mag_pilot";

        // Turn Coordinator
        private const string TC_ROLL_PILOT = @"sim/cockpit2/gauges/indicators/turn_rate_roll_deg_pilot";
        private const string TC_SLIP = @"sim/cockpit2/gauges/indicators/slip_deg";

        // Vertical Speed Indicator
        private const string VSI_READING_PILOT = @"sim/cockpit2/gauges/indicators/vvi_fpm_pilot";

        // NAV1
        private const string NAV1_CDI_DEF_DOTS_PILOT = @"sim/cockpit2/radios/indicators/nav1_hdef_dots_pilot";
        private const string NAV1_OBS_DEG_MAG_PILOT = @"sim/cockpit2/radios/actuators/nav1_obs_deg_mag_pilot";
        private const string NAV1_GS_DEF_DOTS_PILOT = @"sim/cockpit2/radios/indicators/nav1_vdef_dots_pilot";
        private const string NAV1_NEEDLES_OVERRIDE = @"sim/operation/override/override_nav1_needles";

        // NAV2
        private const string NAV2_CDI_DEF_DOTS_COPILOT = @"sim/cockpit2/radios/indicators/nav2_hdef_dots_copilot";
        private const string NAV2_OBS_DEG_MAG_COPILOT = @"sim/cockpit2/radios/actuators/nav2_obs_deg_mag_copilot";
        private const string NAV2_NEEDLES_OVERRIDE = @"sim/operation/override/override_nav2_needles";

        // ADF
        private const string ADF1_RELATIVE_BEARING_PILOT = @"sim/cockpit2/radios/indicators/adf1_relative_bearing_deg";
        private const string ADF1_CARD_HEADING_PILOT = @"sim/cockpit2/radios/actuators/adf1_card_heading_deg_mag_pilot";
        private const string ADF1_NEEDLES_OVERRIDE = @"sim/operation/override/override_adf";

        // Avionics
        private const string AVIONICS_POWER_ON = @"sim/cockpit2/switches/avionics_power_on";

        public override void BindToSimulator()
        {
            BindDataRefDefinition(ATT_PITCH_VACUUM_PILOT);
            BindDataRefDefinition(ATT_ROLL_VACUUM_PILOT);

            BindDataRefDefinition(ASI_CAS_PILOT);

            BindDataRefDefinition(ALT_READING_PILOT);
            BindDataRefDefinition(ALT_BARO_SETTING_PILOT);

            BindDataRefDefinition(HDG_READING_VACUUM_PILOT);
            BindDataRefDefinition(HDG_DG_DRIFT);
            BindDataRefDefinition(HDG_HEADING_BUG_PILOT);

            BindDataRefDefinition(TC_ROLL_PILOT);
            BindDataRefDefinition(TC_SLIP);

            BindDataRefDefinition(VSI_READING_PILOT);

            BindDataRefDefinition(NAV1_CDI_DEF_DOTS_PILOT);
            BindDataRefDefinition(NAV1_OBS_DEG_MAG_PILOT);
            BindDataRefDefinition(NAV1_GS_DEF_DOTS_PILOT);
            BindDataRefDefinition(NAV1_NEEDLES_OVERRIDE);

            BindDataRefDefinition(NAV2_CDI_DEF_DOTS_COPILOT);
            BindDataRefDefinition(NAV2_OBS_DEG_MAG_COPILOT);
            BindDataRefDefinition(NAV2_NEEDLES_OVERRIDE);

            BindDataRefDefinition(ADF1_RELATIVE_BEARING_PILOT);
            BindDataRefDefinition(ADF1_CARD_HEADING_PILOT);
            BindDataRefDefinition(ADF1_NEEDLES_OVERRIDE);

            BindDataRefDefinition(AVIONICS_POWER_ON);
        }

        // Attitude Indicator
        public float AttitudePitchVacuumPilot
        {
            get => ReadCacheDataRefSingle<float>(ATT_PITCH_VACUUM_PILOT);
            set => WriteCacheDataRefSingle<float>(ATT_PITCH_VACUUM_PILOT, value);
        }

        public float AttitudeRollVacuumPilot
        {
            get => ReadCacheDataRefSingle<float>(ATT_ROLL_VACUUM_PILOT);
            set => WriteCacheDataRefSingle<float>(ATT_ROLL_VACUUM_PILOT, value);
        }

        // Airspeed Indicator
        public float AirspeedCalibratedPilot
        {
            get => ReadCacheDataRefSingle<float>(ASI_CAS_PILOT);
            set => WriteCacheDataRefSingle<float>(ASI_CAS_PILOT, value);
        }

        // Altimeter
        public float AltimeterReadingPilot
        {
            get => ReadCacheDataRefSingle<float>(ALT_READING_PILOT);
            set => WriteCacheDataRefSingle<float>(ALT_READING_PILOT, value);
        }

        public float AltimeterBarometerSettingPilot
        {
            get => ReadCacheDataRefSingle<float>(ALT_BARO_SETTING_PILOT);
            set => WriteCacheDataRefSingle<float>(ALT_BARO_SETTING_PILOT, value);
        }

        // Heading Indicator
        public float HeadingVacuumPilot
        {
            get => ReadCacheDataRefSingle<float>(HDG_READING_VACUUM_PILOT);
            set => WriteCacheDataRefSingle<float>(HDG_READING_VACUUM_PILOT, value);
        }

        public float HeadingDGDrift
        {
            get => ReadCacheDataRefSingle<float>(HDG_DG_DRIFT);
            set => WriteCacheDataRefSingle<float>(HDG_DG_DRIFT, value);
        }

        public float HeadingBugPilot
        {
            get => ReadCacheDataRefSingle<float>(HDG_HEADING_BUG_PILOT);
            set => WriteCacheDataRefSingle<float>(HDG_HEADING_BUG_PILOT, value);
        }

        // Turn Coordinator
        public float TurnCoordinatorRollPilot
        {
            get => ReadCacheDataRefSingle<float>(TC_ROLL_PILOT);
            set => WriteCacheDataRefSingle<float>(TC_ROLL_PILOT, value);
        }

        public float TurnCoordinatorSlip
        {
            get => ReadCacheDataRefSingle<float>(TC_SLIP);
            set => WriteCacheDataRefSingle<float>(TC_SLIP, value);
        }

        // Vertical Speed Indicator
        public float VerticalSpeedPilot
        {
            get => ReadCacheDataRefSingle<float>(VSI_READING_PILOT);
            set => WriteCacheDataRefSingle<float>(VSI_READING_PILOT, value);
        }

        // NAV1
        public float NAV1CDIDeflectionPilot
        {
            get => ReadCacheDataRefSingle<float>(NAV1_CDI_DEF_DOTS_PILOT);
            set => WriteCacheDataRefSingle<float>(NAV1_CDI_DEF_DOTS_PILOT, value);
        }

        public float NAV1OBSDegreePilot
        {
            get => ReadCacheDataRefSingle<float>(NAV1_OBS_DEG_MAG_PILOT);
            set => WriteCacheDataRefSingle<float>(NAV1_OBS_DEG_MAG_PILOT, value);
        }

        public float NAV1GSDeflectionPilot
        {
            get => ReadCacheDataRefSingle<float>(NAV1_GS_DEF_DOTS_PILOT);
            set => WriteCacheDataRefSingle<float>(NAV1_GS_DEF_DOTS_PILOT, value);
        }

        public bool NAV1NeedlesOverride
        {
            get => IntegerToBoolean(ReadCacheDataRefSingle<int>(NAV1_NEEDLES_OVERRIDE));
            set => WriteCacheDataRefSingle<int>(NAV1_NEEDLES_OVERRIDE, BooleanToInteger(value));
        }

        // NAV2
        public float NAV2CDIDeflectionCopilot
        {
            get => ReadCacheDataRefSingle<float>(NAV2_CDI_DEF_DOTS_COPILOT);
            set => WriteCacheDataRefSingle<float>(NAV2_CDI_DEF_DOTS_COPILOT, value);
        }

        public float NAV2OBSDegreeCopilot
        {
            get => ReadCacheDataRefSingle<float>(NAV2_OBS_DEG_MAG_COPILOT);
            set => WriteCacheDataRefSingle<float>(NAV2_OBS_DEG_MAG_COPILOT, value);
        }

        public bool NAV2NeedlesOverride
        {
            get => IntegerToBoolean(ReadCacheDataRefSingle<int>(NAV2_NEEDLES_OVERRIDE));
            set => WriteCacheDataRefSingle<int>(NAV2_NEEDLES_OVERRIDE, BooleanToInteger(value));
        }

        // ADF
        public float ADFReletiveBearingPilot
        {
            get => ReadCacheDataRefSingle<float>(ADF1_RELATIVE_BEARING_PILOT);
            set => WriteCacheDataRefSingle<float>(ADF1_RELATIVE_BEARING_PILOT, value);
        }

        public float ADFCardHeadingPilot
        {
            get => ReadCacheDataRefSingle<float>(ADF1_CARD_HEADING_PILOT);
            set => WriteCacheDataRefSingle<float>(ADF1_CARD_HEADING_PILOT, value);
        }

        public bool ADFNeedlesOverride
        {
            get => IntegerToBoolean(ReadCacheDataRefSingle<int>(ADF1_NEEDLES_OVERRIDE));
            set => WriteCacheDataRefSingle<int>(ADF1_NEEDLES_OVERRIDE, BooleanToInteger(value));
        }

        // Avionics
        public bool AvionicsPowerOn
        {
            get => IntegerToBoolean(ReadCacheDataRefSingle<int>(AVIONICS_POWER_ON));
            set => WriteCacheDataRefSingle<int>(AVIONICS_POWER_ON, BooleanToInteger(value));
        }
    }
}
