using System.Windows;
using Microsoft.Win32;

namespace DatAnnotationViewer;

public partial class App : Application
{
    private void Application_Startup(object sender, StartupEventArgs e)
    {
        // Prompt for a DAT file on startup; exit if the dialog is canceled.
        var dialog = new OpenFileDialog
        {
            Title = "Select a DAT Annotation File",
            Filter = "DAT annotation files (*.dat)|*.dat|All files (*.*)|*.*",
            CheckFileExists = true,
            Multiselect = false
        };

        if (dialog.ShowDialog() != true)
        {
            Shutdown();
            return;
        }

        var window = new MainWindow(dialog.FileName);
        MainWindow = window;
        window.Show();
    }
}
