using System.Net.Http.Headers;
using System.Net.Http.Json;

namespace MachSys.FlightSimulator.XPlane
{
    // X-Plane 12 WebAPI Official Page
    // API: https://developer.x-plane.com/article/x-plane-web-api/
    // DataRef: https://developer.x-plane.com/datarefs/
    // Command: https://www.siminnovations.com/xplane/command/index.php
    // Local Reference: X-Plane\Resources\Plugins
    public class WebAPIClient
    {
        public const string DefaultLocalHostBaseAddress = "http://127.0.0.1:8086/";
        public static readonly TimeSpan DefaultTimeoutSpan = TimeSpan.FromSeconds(30);

        private HttpClient client;

        protected Dictionary<string, DataRefDefinition> cacheDataRefDefinitions = new Dictionary<string, DataRefDefinition>();
        protected Dictionary<string, CommandDefinition> cacheCommandDefinitions = new Dictionary<string, CommandDefinition>();

        public WebAPIClient(string baseUri = DefaultLocalHostBaseAddress, TimeSpan? timeout = null)
        {
            client = new HttpClient
            {
                BaseAddress = new Uri(baseUri),
                Timeout = timeout ?? DefaultTimeoutSpan
            };
        }

        public virtual void BindToSimulator() { }

        #region DataRefs
        protected DataRefDefinition BindDataRefDefinition(string dataRefName)
        {
            var definition = GetDataRefDefinition(dataRefName);

            if (cacheDataRefDefinitions.ContainsKey(dataRefName))
                cacheDataRefDefinitions[dataRefName] = definition;
            else
                cacheDataRefDefinitions.Add(dataRefName, definition);

            return definition;
        }

        public DataRefDefinition GetDataRefDefinition(string dataRefName)
        {
            string url = string.Format("api/v3/datarefs?filter[name]={0}",
                Uri.EscapeDataString(dataRefName));

            var result = SendRESTJson<DataListWrapper<DataRefDefinition>>
                (url, HttpMethod.Get);

            return result!.Data.Single();
        }

        public TData ReadCacheDataRefSingle<TData>(string dataRefName)
            => ReadDataRefSingle<TData>(cacheDataRefDefinitions[dataRefName].ID);

        public void WriteCacheDataRefSingle<TData>(string dataRefName, TData value)
            => WriteDataRefSingle<TData>(cacheDataRefDefinitions[dataRefName].ID, value);

        public IList<TData> ReadCacheDataRefList<TData>(string dataRefName)
            => ReadDataRefList<TData>(cacheDataRefDefinitions[dataRefName].ID);

        public void WriteCacheDataRefList<TData>(string dataRefName, IList<TData> value)
            => WriteDataRefList<TData>(cacheDataRefDefinitions[dataRefName].ID, value);

        public TData ReadDataRefSingle<TData>(long dataRefID)
            => SendRESTJson<DataWrapper<TData>>(
                $"api/v3/datarefs/{dataRefID}/value", HttpMethod.Get)!.Data;

        public void WriteDataRefSingle<TData>(long dataRefID, TData value)
            => SendRESTString($"api/v3/datarefs/{dataRefID}/value",
                HttpMethod.Patch, jsonBody: new DataWrapper<TData> { Data = value });

        public IList<TData> ReadDataRefList<TData>(long dataRefID)
            => SendRESTJson<DataListWrapper<TData>>(
                $"api/v3/datarefs/{dataRefID}/value", HttpMethod.Get)!.Data;

        public void WriteDataRefList<TData>(long dataRefID, IList<TData> value)
            => SendRESTString($"api/v3/datarefs/{dataRefID}/value",
                HttpMethod.Patch, jsonBody: new DataListWrapper<TData> { Data = value });

        public TData ReadDataRefSingle<TData>(DataRefDefinition dataRef)
            => ReadDataRefSingle<TData>(dataRef.ID);

        public void WriteDataRefSingle<TData>(DataRefDefinition dataRef, TData value)
            => WriteDataRefSingle<TData>(dataRef.ID, value);

        public TData ReadDataRefSingle<TData>(string name)
            => ReadDataRefSingle<TData>(GetDataRefDefinition(name).ID);

        public void WriteDataRefSingle<TData>(string name, TData value)
            => WriteDataRefSingle<TData>(GetDataRefDefinition(name).ID, value);
        #endregion DataRefs

        #region Commands
        protected CommandDefinition BindCommandDefinition(string commandName)
        {
            var definition = GetCommandDefinition(commandName);

            if (cacheCommandDefinitions.ContainsKey(commandName))
                cacheCommandDefinitions[commandName] = definition;
            else
                cacheCommandDefinitions.Add(commandName, definition);

            return definition;
        }

        public CommandDefinition GetCommandDefinition(string commandName)
        {
            string url = string.Format("api/v3/commands?filter[name]={0}",
               Uri.EscapeDataString(commandName));

            var result = SendRESTJson<DataListWrapper<CommandDefinition>>
                (url, HttpMethod.Get);

            return result!.Data.Single();
        }

        public void TriggerCacheCommand(string commandName, float duration = 0)
            => TriggerCommand(cacheCommandDefinitions[commandName].ID, duration);

        public void TriggerCommand(long dataRefID, float duration = 0)
            => SendRESTString($"api/v3/command/{dataRefID}/activate",
                HttpMethod.Post, jsonBody: new CommandTriggerParameter { Duration = duration });

        public void TriggerCommand(CommandDefinition command, float duration = 0)
            => TriggerCommand(command.ID, duration);

        public void TriggerCommand(string commandName, float duration = 0)
            => TriggerCommand(GetCommandDefinition(commandName).ID, duration);
        #endregion Commands

        public string? SendRESTString(string url, HttpMethod method,
            Dictionary<string, string>? headers = null,
            object? jsonBody = null)
            => SendRESTRequest<string>(url, method,
                x => x.Content.ReadAsStringAsync().Result,
                headers, jsonBody);

        public TReturn? SendRESTJson<TReturn>(string url, HttpMethod method,
            Dictionary<string, string>? headers = null,
            object? jsonBody = null)
            => SendRESTRequest<TReturn>(url, method,
                x => x.Content.ReadFromJsonAsync<TReturn>().Result,
                headers, jsonBody);

        private TReturn? SendRESTRequest<TReturn>(string url, HttpMethod method,
            Func<HttpResponseMessage, TReturn?> getResult,
            Dictionary<string, string>? headers = null,
            object? jsonBody = null)
        {
            using var request = new HttpRequestMessage(method, url);

            request.Headers.Accept.Add(MediaTypeWithQualityHeaderValue.Parse("application/json"));

            if (headers != null)
                foreach (var (key, value) in headers)
                    request.Headers.TryAddWithoutValidation(key, value);

            if (jsonBody != null)
                request.Content = JsonContent.Create(jsonBody);

            var response = client.SendAsync(request).Result;

            TReturn? result = getResult(response);

            if (!response.IsSuccessStatusCode)
                throw new HttpRequestException($"HTTP {(int)response.StatusCode}: {result}");

            return result;
        }

        protected static int BooleanToInteger(bool value) => value ? 1 : 0;
        protected static bool IntegerToBoolean(int value) => value != 0;
    }
}