using System.Drawing;
using System.Runtime.InteropServices;

namespace VirtualDesktopCaptureTest;

// WGC generally captures the DWM extended window frame (not just its client area).
// Translate the HWND's CLIENT origin to coordinates in the captured bitmap.
internal static class ClientArea
{
    [StructLayout(LayoutKind.Sequential)]
    private struct Rect { public int Left, Top, Right, Bottom; }
    [StructLayout(LayoutKind.Sequential)]
    private struct Point { public int X, Y; }

    [DllImport("user32.dll")]
    private static extern bool GetClientRect(nint hwnd, out Rect rect);
    [DllImport("user32.dll")]
    private static extern bool ClientToScreen(nint hwnd, ref Point point);
    [DllImport("dwmapi.dll")]
    private static extern int DwmGetWindowAttribute(nint hwnd, int attribute, out Rect rect, int cbAttribute);

    public static Rectangle GetCaptureCrop(nint hwnd, int bitmapWidth, int bitmapHeight)
    {
        if (!GetClientRect(hwnd, out var client) ||
            DwmGetWindowAttribute(hwnd, 9, out var windowFrame, Marshal.SizeOf<Rect>()) != 0)
            return new Rectangle(0, 0, bitmapWidth, bitmapHeight);

        var origin = new Point();
        if (!ClientToScreen(hwnd, ref origin))
            return new Rectangle(0, 0, bitmapWidth, bitmapHeight);

        int x = Math.Max(0, origin.X - windowFrame.Left);
        int y = Math.Max(0, origin.Y - windowFrame.Top);
        int w = client.Right - client.Left;
        int h = client.Bottom - client.Top;

        // Some capture drivers include a slightly different outer boundary / DPI rounding.
        // Clamp rather than reading outside the capture bitmap.
        if (x >= bitmapWidth || y >= bitmapHeight || w <= 0 || h <= 0)
            return new Rectangle(0, 0, bitmapWidth, bitmapHeight);
        return new Rectangle(x, y, Math.Min(w, bitmapWidth - x), Math.Min(h, bitmapHeight - y));
    }
}
