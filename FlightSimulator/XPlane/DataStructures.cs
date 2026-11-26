using System.Text.Json.Serialization;

namespace MachSys.FlightSimulator.XPlane
{
    public class DataWrapper<TData>
    {
        [JsonPropertyName("data")]
        public TData Data { get; set; }
    }

    public class DataListWrapper<TData>
    {
        [JsonPropertyName("data")]
        public IList<TData> Data { get; set; }
    }

    public class DataRefDefinition
    {
        [JsonPropertyName("id")]
        public long ID { get; set; }
        [JsonPropertyName("name")]
        public string Name { get; set; }
        [JsonPropertyName("value_type")]
        public string ValueType { get; set; }
        [JsonPropertyName("is_writable")]
        public bool Writable { get; set; }
    }

    public class CommandDefinition
    {
        [JsonPropertyName("id")]
        public long ID { get; set; }
        [JsonPropertyName("name")]
        public string Name { get; set; }
        [JsonPropertyName("description")]
        public string Description { get; set; }
    }

    public class CommandTriggerParameter
    {
        [JsonPropertyName("duration")]
        public float Duration { get; set; }
    }
}
