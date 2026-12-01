# TWF Multi-Model Super-Ensemble - Streamlit Launcher (Isolated meteo_model env)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$mambaRoot = Join-Path $projectRoot ".micromamba"
$env:MAMBA_ROOT_PREFIX = $mambaRoot
$env:TEMP = Join-Path $mambaRoot "tmp"
$env:TMP = Join-Path $mambaRoot "tmp"
$env:MPLCONFIGDIR = Join-Path $projectRoot "data\mplconfig"

& (Join-Path $mambaRoot "bin\micromamba.exe") run -n meteo_model --root-prefix $mambaRoot streamlit run (Join-Path $projectRoot "app.py")
