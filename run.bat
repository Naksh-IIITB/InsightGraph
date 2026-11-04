@echo off
REM InsightGraph launcher (Windows)
REM Auto-creates a virtual environment, installs dependencies, ensures the local
REM Ollama models are present, then starts the Streamlit app.
setlocal
cd /d "%~dp0"

set LLM_MODEL=llama3.1:8b
set EMBED_MODEL=nomic-embed-text

echo ==^> InsightGraph setup

REM 1. Python check
where python >nul 2>&1
if errorlevel 1 (
  echo ERROR: Python is not installed. Install Python 3.11+ and re-run.
  exit /b 1
)

REM 2. Virtual environment + dependencies
if not exist ".venv" (
  echo ==^> Creating virtual environment ^(.venv^)
  python -m venv .venv
)
call .venv\Scripts\activate.bat
echo ==^> Installing dependencies
python -m pip install --upgrade pip >nul
python -m pip install -r requirements.txt

REM 3. Ollama check
where ollama >nul 2>&1
if errorlevel 1 (
  echo.
  echo ERROR: Ollama is not installed. InsightGraph runs fully offline on a
  echo        local Ollama server. Install it from https://ollama.com/download
  echo        then re-run this script.
  exit /b 1
)

echo ==^> Ensuring local models are present ^(first run downloads them^)
ollama pull %LLM_MODEL%
ollama pull %EMBED_MODEL%

REM 4. Launch
echo.
echo ==^> Starting InsightGraph at http://localhost:8501
streamlit run insightgraph\ui\app.py

endlocal
