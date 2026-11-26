using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text;

namespace VirtualDesktopCaptureTest;

public sealed record WindowItem(nint Handle, string Title, string ProcessName)
{
    public override string ToString() => $"{Title}  [{ProcessName}] (0x{Handle:X})";
}

public static class WindowFinder
{
    private delegate bool EnumWindowsProc(nint hwnd, nint lParam);

    [DllImport("user32.dll")]
    private static extern bool EnumWindows(EnumWindowsProc callback, nint lParam);
    [DllImport("user32.dll", CharSet = CharSet.Unicode)]
    private static extern int GetWindowTextW(nint hwnd, StringBuilder text, int maxCount);
    [DllImport("user32.dll")]
    private static extern int GetWindowTextLengthW(nint hwnd);
    [DllImport("user32.dll")]
    private static extern bool IsWindowVisible(nint hwnd);
    [DllImport("user32.dll")]
    private static extern uint GetWindowThreadProcessId(nint hwnd, out uint processId);
    [DllImport("user32.dll")]
    public static extern bool IsWindow(nint hwnd);

    public static IReadOnlyList<WindowItem> ListWindows()
    {
        var results = new List<WindowItem>();
        EnumWindows((hwnd, _) =>
        {
            // Non-active virtual desktop windows can report invisible on some builds.
            // Do not filter on IsWindowVisible; instead require a title.
            int length = GetWindowTextLengthW(hwnd);
            if (length <= 0 || length > 4096) return true;
            var sb = new StringBuilder(length + 1);
            GetWindowTextW(hwnd, sb, sb.Capacity);
            var title = sb.ToString().Trim();
            if (title.Length == 0) return true;
            GetWindowThreadProcessId(hwnd, out uint pid);
            string processName;
            try { using var p = Process.GetProcessById((int)pid); processName = p.ProcessName; }
            catch { processName = "unknown"; }
            results.Add(new WindowItem(hwnd, title, processName));
            return true;
        }, 0);
        return results.OrderBy(w => w.ProcessName).ThenBy(w => w.Title).ToArray();
    }
}
