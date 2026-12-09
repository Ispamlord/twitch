# Use the project-local environment without modifying the system PATH permanently.
$projectRoot = Split-Path -Parent $PSScriptRoot
$pythonExecutable = Join-Path $projectRoot '.venv\Scripts\python.exe'
$ffmpegRoot = Join-Path $projectRoot '.tools\ffmpeg'
$ffmpegExecutable = Get-ChildItem -LiteralPath $ffmpegRoot -Filter ffmpeg.exe -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1
if ($ffmpegExecutable) { $env:PATH = "$($ffmpegExecutable.DirectoryName);$env:PATH" }
& $pythonExecutable -m video_highlight @args
exit $LASTEXITCODE
