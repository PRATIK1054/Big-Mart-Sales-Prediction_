$ErrorActionPreference = "Stop"

Set-Location $PSScriptRoot

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    throw "uv is required to set up Python 3.12 for this project. Install uv, then run this script again."
}

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    uv venv .venv --python 3.12
}

uv pip install --python ".\.venv\Scripts\python.exe" -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
