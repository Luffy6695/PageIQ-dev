# Launch the PageIQ API with TrOCR handwriting OCR ENABLED (local dev).
#
# Why this script exists:
#   * TrOCR needs torch + transformers, which are installed in the SYSTEM Python
#     (Python311), NOT in backend/.venv. Launching with the wrong interpreter makes
#     TrOCR report unavailable and silently fall back to Tesseract -> handwritten
#     pages classify as "unknown" (the symptom in the UI).
#   * The committed config/settings.yaml is deliberately Tesseract-only (so the
#     default install and the offline container test need no torch). This script
#     points SETTINGS_CONFIG_PATH at config/settings.local.yaml, which flips
#     handwriting_ocr_engine -> trocr and sets trocr_weights_path to the local model.
#
# Usage (from the repo root):
#   ./scripts/run_api_trocr.ps1
#
# First-page TrOCR call loads the model (~1.3 GB) and is slow; subsequent pages reuse it.

$ErrorActionPreference = "Stop"

# System Python that has torch/transformers (adjust if yours differs).
$PythonExe = "C:\Users\prane\AppData\Local\Programs\Python\Python311\python.exe"

# Repo root = parent of this script's folder.
$RepoRoot = Split-Path -Parent $PSScriptRoot
$LocalSettings = Join-Path $RepoRoot "config\settings.local.yaml"

if (-not (Test-Path $PythonExe)) {
    throw "System Python not found at $PythonExe. Edit `$PythonExe in this script to point at the interpreter that has torch + transformers."
}
if (-not (Test-Path $LocalSettings)) {
    throw "Local settings override not found at $LocalSettings. Create it from config/settings.yaml with handwriting_ocr_engine: trocr and a valid trocr_weights_path."
}

# Fail fast if the deps really aren't there, with a clear message.
& $PythonExe -c "import torch, transformers" 2>$null
if ($LASTEXITCODE -ne 0) {
    throw "torch/transformers not importable under $PythonExe. Install them into that interpreter, or point `$PythonExe at the one that has them."
}

$env:SETTINGS_CONFIG_PATH = $LocalSettings
Write-Host "TrOCR enabled via $LocalSettings" -ForegroundColor Green
Write-Host "Starting API on http://127.0.0.1:8000 ..." -ForegroundColor Green

Push-Location $RepoRoot
try {
    & $PythonExe -m backend.api --host 127.0.0.1 --port 8000
}
finally {
    Pop-Location
}
