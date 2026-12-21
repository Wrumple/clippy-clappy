<#
  Installs Clippy Clappy from its latest GitHub release:

      irm https://raw.githubusercontent.com/Wrumple/clippy-clappy/main/install.ps1 | iex

  Downloads the release zip, checks its SHA-256 against the release's checksum file, unpacks
  `clippy-clappy.exe` into %LOCALAPPDATA%\ClippyClappy\bin, adds that folder to your user Path
  (unless $env:CLIPPY_CLAPPY_NO_PATH is set), and runs `clippy-clappy --doctor`.

  Options, set before the line above:
      $env:CLIPPY_CLAPPY_VERSION = 'v0.15.0'   a release other than the latest
      $env:CLIPPY_CLAPPY_NO_PATH = '1'         skip adding the install folder to your user Path
#>
& {
    $ErrorActionPreference = 'Stop'
    $ProgressPreference = 'SilentlyContinue'
    [Net.ServicePointManager]::SecurityProtocol =
        [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

    $repo = 'Wrumple/clippy-clappy'
    $target = 'x86_64-pc-windows-msvc'
    if (-not [Environment]::Is64BitOperatingSystem) { throw 'Clippy Clappy needs 64-bit Windows.' }

    $api = "https://api.github.com/repos/$repo/releases/latest"
    if ($env:CLIPPY_CLAPPY_VERSION) {
        $api = "https://api.github.com/repos/$repo/releases/tags/$($env:CLIPPY_CLAPPY_VERSION)"
    }
    $release = Invoke-RestMethod -Uri $api -Headers @{ 'User-Agent' = 'clippy-clappy-install' }
    $zip = $release.assets | Where-Object { $_.name -like "clippy-clappy-*-$target.zip" } | Select-Object -First 1
    if (-not $zip) { throw "Release $($release.tag_name) has no zip for $target." }
    $sum = $release.assets | Where-Object { $_.name -eq "$($zip.name).sha256" } | Select-Object -First 1
    if (-not $sum) { throw "Release $($release.tag_name) has no checksum for $($zip.name)." }

    $work = Join-Path ([IO.Path]::GetTempPath()) ('clippy-clappy-install-' + [Guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Path $work | Out-Null
    try {
        $zipFile = Join-Path $work $zip.name
        $sumFile = Join-Path $work $sum.name
        Write-Host "Downloading Clippy Clappy $($release.tag_name)"
        Invoke-WebRequest -Uri $zip.browser_download_url -OutFile $zipFile -UseBasicParsing
        Invoke-WebRequest -Uri $sum.browser_download_url -OutFile $sumFile -UseBasicParsing

        $want = (((Get-Content -Path $sumFile -Raw).Trim()) -split '\s+')[0].ToLower()
        $sha = [Security.Cryptography.SHA256]::Create()
        $stream = [IO.File]::OpenRead($zipFile)
        try { $have = -join ($sha.ComputeHash($stream) | ForEach-Object { $_.ToString('x2') }) }
        finally { $stream.Dispose(); $sha.Dispose() }
        if ($want -ne $have) { throw "Checksum mismatch for $($zip.name): expected $want, got $have." }

        $unpacked = Join-Path $work 'unpacked'
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        [IO.Compression.ZipFile]::ExtractToDirectory($zipFile, $unpacked)
        $src = Join-Path $unpacked 'clippy-clappy.exe'
        if (-not (Test-Path $src)) { throw "$($zip.name) holds no clippy-clappy.exe." }

        $destDir = Join-Path $env:LOCALAPPDATA 'ClippyClappy\bin'
        New-Item -ItemType Directory -Force -Path $destDir | Out-Null
        foreach ($f in Get-ChildItem -Path $unpacked -File) {
            Copy-Item -Path $f.FullName -Destination (Join-Path $destDir $f.Name) -Force
        }

        if (-not $env:CLIPPY_CLAPPY_NO_PATH) {
            $userPath = [Environment]::GetEnvironmentVariable('Path', 'User')
            $parts = @()
            if ($userPath) { $parts = $userPath -split ';' | Where-Object { $_ } }
            $norm = $destDir.TrimEnd('\').ToLowerInvariant()
            $has = $parts | Where-Object { $_.TrimEnd('\').ToLowerInvariant() -eq $norm }
            if (-not $has) {
                $next = (@($parts) + $destDir) -join ';'
                [Environment]::SetEnvironmentVariable('Path', $next, 'User')
                if (($env:Path -split ';' | ForEach-Object { $_.TrimEnd('\').ToLowerInvariant() }) -notcontains $norm) {
                    $env:Path = "$env:Path;$destDir"
                }
            }
        }

        $exe = Join-Path $destDir 'clippy-clappy.exe'
        Write-Host "Installed to $exe"
        & $exe --doctor
    }
    finally {
        Remove-Item -Path $work -Recurse -Force -ErrorAction SilentlyContinue
    }
}
