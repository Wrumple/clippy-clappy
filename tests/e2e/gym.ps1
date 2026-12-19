# A full-screen window of ordinary controls for e2e_gym.py to aim commands at.
# It covers the whole screen and stays on top, so a wrong click by the vision model lands
# on this window and nowhere else. Every change is written to -StateFile as JSON;
# e2e_gym.py drives it through -CmdFile (reset, focus <control>, set <control>=<value>, quit).
param(
    [Parameter(Mandatory = $true)][string]$StateFile,
    [Parameter(Mandatory = $true)][string]$CmdFile,
    # The test run that owns this window: the window closes when that process is gone.
    [int]$ParentPid = 0
)

Add-Type -AssemblyName System.Windows.Forms, System.Drawing
Add-Type -Namespace Gym -Name Dpi -MemberDefinition '[DllImport("user32.dll")] public static extern bool SetProcessDPIAware();'
[void][Gym.Dpi]::SetProcessDPIAware()
[System.Windows.Forms.Application]::EnableVisualStyles()

$script:events = New-Object System.Collections.ArrayList
$script:gen = 0
$script:last = ''

$form = New-Object System.Windows.Forms.Form
$form.Text = 'Clippy Gym'
$form.FormBorderStyle = 'None'
$form.StartPosition = 'Manual'
$form.Bounds = [System.Windows.Forms.Screen]::PrimaryScreen.Bounds
$form.TopMost = $true
$form.KeyPreview = $true
$form.Font = New-Object System.Drawing.Font('Segoe UI', 11)
$screenGfx = [System.Drawing.Graphics]::FromHwnd([IntPtr]::Zero)
$scale = $screenGfx.DpiX / 96.0
$screenGfx.Dispose()
function S([int]$v) { [int]($v * $scale) }

function Add-Label([string]$text, [int]$x, [int]$y) {
    $l = New-Object System.Windows.Forms.Label
    $l.Text = $text; $l.AutoSize = $true; $l.Location = New-Object System.Drawing.Point((S $x), (S $y))
    $form.Controls.Add($l); $l
}
function Add-Box([string]$name, [int]$x, [int]$y, [int]$w) {
    $t = New-Object System.Windows.Forms.TextBox
    $t.Name = $name; $t.AccessibleName = $name
    $t.Location = New-Object System.Drawing.Point((S $x), (S $y)); $t.Width = (S $w)
    $form.Controls.Add($t); $t
}
function Add-Button([string]$text, [int]$x, [int]$y) {
    $b = New-Object System.Windows.Forms.Button
    $b.Text = $text; $b.Name = $text
    $b.Location = New-Object System.Drawing.Point((S $x), (S $y)); $b.Size = New-Object System.Drawing.Size((S 120), (S 38))
    $b.Add_Click({ param($s, $e) [void]$script:events.Add("click:" + $s.Text) })
    $form.Controls.Add($b); $b
}

# Menu bar
$menu = New-Object System.Windows.Forms.MenuStrip
foreach ($top in @(@('File', 'New', 'Export', 'Print'), @('Edit', 'Undo', 'Clear'), @('View', 'Zoom in', 'Zoom out'), @('Help', 'About'))) {
    $m = New-Object System.Windows.Forms.ToolStripMenuItem($top[0])
    foreach ($sub in $top[1..($top.Length - 1)]) {
        $item = New-Object System.Windows.Forms.ToolStripMenuItem($sub)
        $item.Tag = $top[0] + '>' + $sub
        $item.Add_Click({ param($s, $e) [void]$script:events.Add("menu:" + $s.Tag) })
        [void]$m.DropDownItems.Add($item)
    }
    [void]$menu.Items.Add($m)
}
$form.MainMenuStrip = $menu

# Text fields
[void](Add-Label 'Name' 40 64);   $name = Add-Box 'Name' 140 60 280
[void](Add-Label 'City' 40 108);  $city = Add-Box 'City' 140 104 280
[void](Add-Label 'Amount' 40 152); $amount = Add-Box 'Amount' 140 148 280
$amount.Add_KeyDown({ param($s, $e) if ($e.KeyCode -eq 'Return') { [void]$script:events.Add('enter:Amount'); $e.SuppressKeyPress = $true } })

# Check boxes
$remember = New-Object System.Windows.Forms.CheckBox
$remember.Text = 'Remember me'; $remember.AutoSize = $true; $remember.Location = New-Object System.Drawing.Point((S 40), (S 204))
$dark = New-Object System.Windows.Forms.CheckBox
$dark.Text = 'Dark mode'; $dark.AutoSize = $true; $dark.Location = New-Object System.Drawing.Point((S 40), (S 240))
$form.Controls.AddRange(@($remember, $dark))

# Radio buttons
$sizeBox = New-Object System.Windows.Forms.GroupBox
$sizeBox.Text = 'Size'; $sizeBox.Location = New-Object System.Drawing.Point((S 40), (S 290)); $sizeBox.Size = New-Object System.Drawing.Size((S 380), (S 70))
$radios = @()
$rx = 16
foreach ($r in 'Small', 'Medium', 'Large') {
    $rb = New-Object System.Windows.Forms.RadioButton
    $rb.Text = $r; $rb.AutoSize = $true; $rb.Location = New-Object System.Drawing.Point((S $rx), (S 28))
    $sizeBox.Controls.Add($rb); $radios += $rb; $rx += 120
}
$radios[1].Checked = $true
$form.Controls.Add($sizeBox)

# Drop-down and list
[void](Add-Label 'Color' 520 64)
$color = New-Object System.Windows.Forms.ComboBox
$color.Name = 'Color'; $color.AccessibleName = 'Color'; $color.DropDownStyle = 'DropDownList'
[void]$color.Items.AddRange(@('Red', 'Green', 'Blue', 'Yellow'))
$color.Location = New-Object System.Drawing.Point((S 620), (S 60)); $color.Width = (S 220)
[void](Add-Label 'Fruit' 520 108)
$fruit = New-Object System.Windows.Forms.ListBox
$fruit.Name = 'Fruit'; $fruit.AccessibleName = 'Fruit'
[void]$fruit.Items.AddRange(@('Apple', 'Banana', 'Cherry', 'Mango', 'Peach'))
$fruit.Location = New-Object System.Drawing.Point((S 620), (S 104)); $fruit.Size = New-Object System.Drawing.Size((S 220), (S 150))
$form.Controls.AddRange(@($color, $fruit))

# Notes
[void](Add-Label 'Notes' 40 384)
$notes = New-Object System.Windows.Forms.TextBox
$notes.Name = 'Notes'; $notes.AccessibleName = 'Notes'; $notes.Multiline = $true; $notes.AcceptsReturn = $true
$notes.Location = New-Object System.Drawing.Point((S 40), (S 416)); $notes.Size = New-Object System.Drawing.Size((S 900), (S 260))
$form.Controls.Add($notes)

# Buttons
$save = Add-Button 'Save' 40 700
[void](Add-Button 'Export' 180 700)
[void](Add-Button 'Cancel' 320 700)
[void](Add-Button 'Refresh' 460 700)

$status = New-Object System.Windows.Forms.Label
$status.AutoSize = $true; $status.Location = New-Object System.Drawing.Point((S 40), (S 760)); $status.ForeColor = [System.Drawing.Color]::Gray
$form.Controls.Add($status)
$form.Controls.Add($menu)

$named = @{ name = $name; city = $city; amount = $amount; notes = $notes; save = $save; color = $color; fruit = $fruit; remember = $remember; dark = $dark }

function Reset-Gym {
    foreach ($t in $name, $city, $amount, $notes) { $t.Text = '' }
    $remember.Checked = $false; $dark.Checked = $false
    $radios[1].Checked = $true
    $color.SelectedIndex = -1; $fruit.ClearSelected()
    $script:events.Clear()
    $script:gen++
    [void]$save.Focus()
}

function Write-State {
    $focus = if ($form.ActiveControl) { if ($form.ActiveControl.Name) { $form.ActiveControl.Name } else { $form.ActiveControl.Text } } else { '' }
    $size = ($radios | Where-Object { $_.Checked } | Select-Object -First 1).Text
    $state = [ordered]@{
        gen = $script:gen; name = $name.Text; city = $city.Text; amount = $amount.Text; notes = $notes.Text
        remember = $remember.Checked; dark = $dark.Checked; size = "$size"
        color = "$($color.SelectedItem)"; fruit = "$($fruit.SelectedItem)"
        events = @($script:events); focus = "$focus"; active = ([System.Windows.Forms.Form]::ActiveForm -eq $form)
    }
    $json = $state | ConvertTo-Json -Compress
    if ($json -ne $script:last) {
        $script:last = $json
        $status.Text = "$focus  |  " + (@($script:events) -join ', ')
        try { [System.IO.File]::WriteAllText($StateFile, $json) } catch { $script:last = '' }
    }
}

$timer = New-Object System.Windows.Forms.Timer
$timer.Interval = 80
$script:ticks = 0
$form.Add_KeyDown({ param($s, $e) if ($e.Control -and $e.Shift -and $e.KeyCode -eq 'Q') { $form.Close() } })
$timer.Add_Tick({
    $script:ticks++
    if ($ParentPid -gt 0 -and ($script:ticks % 12) -eq 0 -and -not (Get-Process -Id $ParentPid -ErrorAction SilentlyContinue)) {
        $form.Close(); return
    }
    if (Test-Path -LiteralPath $CmdFile) {
        $lines = @()
        try { $lines = @(Get-Content -LiteralPath $CmdFile); Remove-Item -LiteralPath $CmdFile -Force } catch { }
        foreach ($line in $lines) {
            $verb, $arg = $line.Trim() -split ' ', 2
            switch ($verb) {
                'reset' { Reset-Gym }
                'focus' { if ($named.ContainsKey($arg)) { [void]$named[$arg].Focus() } }
                'set' {
                    $k, $v = $arg -split '=', 2
                    $c = $named[$k]
                    if ($c -is [System.Windows.Forms.CheckBox]) { $c.Checked = ($v -eq 'true') } elseif ($c) { $c.Text = $v }
                }
                'front' { $form.Activate() }
                'quit' { $form.Close() }
            }
        }
    }
    Write-State
})
$form.Add_Shown({ Reset-Gym; $form.Activate(); $timer.Start() })
[System.Windows.Forms.Application]::Run($form)
