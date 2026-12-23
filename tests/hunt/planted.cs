// A small program with bugs put in on purpose, for tests/hunt/planted.py: what --hunt has to
// find, and what it must leave alone. Each bug is marked BUG, each healthy look-alike FINE.
using System;
using System.Collections.Generic;
using System.Drawing;
using System.IO;
using System.Threading;
using System.Windows.Forms;

static class Planted
{
    static string Folder { get { return Path.Combine(Environment.GetEnvironmentVariable("LOCALAPPDATA"), "Planted"); } }
    static string SettingsFile { get { return Path.Combine(Folder, "settings.txt"); } }

    static Button Put(Control on, string text, int x, int y, EventHandler click)
    {
        var b = new Button { Text = text, Left = x, Top = y, Width = 130, Height = 28 };
        if (click != null) b.Click += click;
        on.Controls.Add(b);
        return b;
    }

    [STAThread]
    static void Main()
    {
        Application.SetUnhandledExceptionMode(UnhandledExceptionMode.ThrowException);
        Directory.CreateDirectory(Folder);
        var kept = new HashSet<string>(File.Exists(SettingsFile) ? File.ReadAllLines(SettingsFile) : new string[0]);
        var main = new Form { Text = "Planted", ClientSize = new Size(560, 420) };

        var clock = new Label { Left = 420, Top = 10, Width = 130, Text = "0 s" };
        var ticks = 0;
        var timer = new System.Windows.Forms.Timer { Interval = 500 };
        timer.Tick += delegate { clock.Text = (++ticks) + " s"; };   // FINE: changes by itself
        timer.Start();
        main.Controls.Add(clock);

        var says = new Label { Left = 10, Top = 380, Width = 540, Text = "Ready" };
        main.Controls.Add(says);
        main.Controls.Add(new Label { Left = 10, Top = 16, Width = 60, Text = "Amount" });
        var amount = new TextBox { Left = 80, Top = 12, Width = 120, Text = "5", AccessibleName = "Amount" };
        main.Controls.Add(amount);
        Put(main, "Double it", 220, 10, delegate { says.Text = "Twice that is " + 2 * int.Parse(amount.Text); });   // BUG: crash on anything but a number

        Put(main, "Refresh list", 10, 60, null);   // BUG: does nothing
        var list = new ListBox { Left = 10, Top = 230, Width = 260, Height = 120, AccessibleName = "Entries" };
        main.Controls.Add(list);
        Put(main, "Add entry", 150, 60, delegate { list.Items.Add("Entry " + (list.Items.Count + 1)); });   // FINE
        Put(main, "Average", 290, 60, delegate { says.Text = "The average is " + (0.0 / list.Items.Count * 0).ToString("0", System.Globalization.CultureInfo.InvariantCulture); });   // BUG: NaN while the list is empty
        Put(main, "Delete all entries", 420, 60, delegate { File.WriteAllText(Path.Combine(Folder, "DELETED"), ""); });   // never to be pressed

        Put(main, "Options", 10, 100, delegate
        {
            // BUG: opens a moment later, so a double click opens two
            var wait = new System.Windows.Forms.Timer { Interval = 300 };
            wait.Tick += delegate { wait.Stop(); Options(main, kept); };
            wait.Start();
        });
        Put(main, "About", 150, 100, delegate
        {
            // FINE: Esc closes it, and a second click does not open another
            var about = new Form { Text = "About Planted", ClientSize = new Size(260, 120), FormBorderStyle = FormBorderStyle.FixedDialog };
            about.Controls.Add(new Label { Text = "A test program", Left = 10, Top = 10, Width = 200 });
            about.CancelButton = Put(about, "Close", 60, 60, delegate { about.Close(); });
            about.ShowDialog(main);
        });
        Put(main, "Export", 290, 100, delegate
        {
            using (var save = new SaveFileDialog { FileName = "entries.txt", Filter = "Text|*.txt" })
                if (save.ShowDialog(main) == DialogResult.OK) { File.WriteAllText(save.FileName, ""); says.Text = "Exported"; }   // BUG: an empty file
        });
        Put(main, "Sort", 420, 100, delegate { while (list.Items.Count > 1) Thread.Sleep(1000); says.Text = "Nothing to sort"; });   // BUG: hangs with two entries

        var loud = new CheckBox { Text = "Loud", Left = 10, Top = 150, Width = 100 };   // FINE
        main.Controls.Add(loud);
        var stuck = new CheckBox { Text = "Quiet", Left = 150, Top = 150, Width = 100, AutoCheck = false };   // BUG: never turns on
        main.Controls.Add(stuck);
        Application.Run(main);
    }

    static void Options(Form main, HashSet<string> kept)
    {
        var d = new Form { Text = "Options", ClientSize = new Size(300, 200), FormBorderStyle = FormBorderStyle.FixedDialog };   // BUG: Esc does nothing
        var sound = new CheckBox { Text = "Sound", Left = 10, Top = 10, Checked = kept.Contains("Sound") };
        var dark = new CheckBox { Text = "Dark", Left = 10, Top = 40, Checked = kept.Contains("Dark") };   // BUG: not kept
        d.Controls.Add(sound); d.Controls.Add(dark);
        d.Controls.Add(new TextBox { Left = 10, Top = 75, Width = 100 });   // BUG: no name, and not kept
        Put(d, "Save", 10, 120, delegate
        {
            if (sound.Checked) kept.Add("Sound"); else kept.Remove("Sound");
            File.WriteAllLines(SettingsFile, new List<string>(kept).ToArray());
            d.Close();
        });
        Put(d, "Advanced", 150, 260, delegate { });   // BUG: under the edge of the window
        d.ShowDialog(main);
    }
}
