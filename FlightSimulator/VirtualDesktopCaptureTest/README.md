# Virtual Desktop Window Capture + YOLO26 (.NET 10 WPF)

Compact viewer for capturing an X-Plane simulator window on another Windows virtual desktop and applying YOLO26 ONNX end-to-end object detection.

## Run

Windows 10/11 x64, .NET 10 SDK, WGC-capable graphics hardware:

```powershell
dotnet restore
dotnet run -c Release
```

1. Run X-Plane on Windows virtual Desktop 2 in non-minimized windowed/borderless mode.
2. Switch to Desktop 1 and launch this app.
3. Click the **⚙** button to show the settings popup. Choose the X-Plane window and **Load ONNX** (`best.onnx`, output `[1,300,6]`). Set class visibility in this popup.
4. Click **Start**. The popup closes automatically. The captured picture fills almost all the window, with compact performance statistics overlaid at the bottom-left. Click ⚙ any time to reopen settings.

### Capture vs display

The application captures the **client area** of the simulator window, not its outer frame/title bar, then crops the top-left 1280×720 pixels. The app itself intentionally has a normal Windows title bar. A client-area crop using ClientToScreen and DWM extended-frame bounds is applied. On some DPI configurations or unusual window decorations a small offset may remain; adjust the crop logic if necessary.

### ONNX expectations

- YOLO26 end-to-end detection model with output `[1,N,6]`: x1,y1,x2,y2,confidence,class_id.
- Input fixed `[1,3,H,W]`, RGB normalized [0,1] with centered gray letterbox (114/255).
- Typical export from 1280×720 training image with `rect=True`: `yolo export model=best.pt format=onnx imgsz=736,1280 nms=False dynamic=False`.
- Class names are loaded from ONNX model metadata `names`, when present.
- End-to-end results are **not passed through additional NMS**.
- By default confidence threshold is **0.25**, change in MainWindow.xaml.cs if needed.

### Performance and caveats

- Single worker, at most one inference in flight; discarded old frames; ArrayPool buffer reuse; WPF WriteableBitmap and overlay drawing.
- Target capture rate: 15fps. Actual speed is limited by WGC capture and ONNX CPU execution.
- Captures with `WgcSharp.CaptureWindow` create a new capture session for every screenshot, **not** a persistent WGC pipeline. This prototype is intended for functional integration rather than guaranteed high throughput.
- Inactive virtual desktop windows are not guaranteed to continue rendering. Windows/X-Plane may return stale frames. `Changed/s` helps identify this.
- CPU inference. For high sustained FPS a persistent Windows.Graphics.Capture + D3D11 pipeline and ONNX Runtime DirectML/CUDA may be required.
- Preview window is WPF, does not need to be on the same virtual desktop as the simulator.
- Original model/YOLO source code was not provided; this implementation follows the confirmed `[1,300,6]` detector output shape.

## Build status

Generated without a Windows .NET SDK runtime. **Not compiled or run** in this environment. If Windows build produces an error, send the exact compiler diagnostic.
