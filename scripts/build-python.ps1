$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$Prefix = Join-Path $Root ".conda"
$Out = Join-Path $Root "dist/windows-x86_64"
$Conda = if ($env:CONDA_EXE) { $env:CONDA_EXE } else { (Get-Command conda -ErrorAction Stop).Source }

if (-not (Test-Path (Join-Path $Prefix "python.exe"))) {
  & $Conda create -y -p $Prefix python=3.11 pip ffmpeg -c conda-forge
}
& $Conda run -p $Prefix --no-capture-output python -m pip install --upgrade pip
& $Conda run -p $Prefix --no-capture-output python -m pip install -r (Join-Path $Root "requirements.txt")
New-Item -ItemType Directory -Force -Path $Out | Out-Null

function Build-Tool($Source, $Name) {
  & $Conda run -p $Prefix --no-capture-output pyinstaller --noconfirm --onefile --clean `
    --hidden-import backports.tarfile --collect-data demucs --collect-all imageio_ffmpeg `
    --collect-binaries torchcodec --name $Name --distpath $Out `
    --workpath (Join-Path $Root ".build/$Name/work") --specpath (Join-Path $Root ".build/$Name/spec") `
    (Join-Path $Root "runtime/$Source")
}
Build-Tool "stem_separator.py" "coversmith-stem-separator"
Build-Tool "yt_downloader.py" "coversmith-yt-downloader"
& $Conda run -p $Prefix --no-capture-output pyinstaller --noconfirm --onefile --clean --exclude-module scipy `
  --add-data "$(Join-Path $Root 'runtime/tone_model.json');." `
  --name "coversmith-tone-analyzer" --distpath $Out `
  --workpath (Join-Path $Root ".build/tone/work") --specpath (Join-Path $Root ".build/tone/spec") `
  (Join-Path $Root "runtime/tone_analyzer.py")
& $Conda run -p $Prefix --no-capture-output python (Join-Path $Root "scripts/write-runtime-manifest.py") $Out
Write-Host "Runtime artifacts: $Out"
