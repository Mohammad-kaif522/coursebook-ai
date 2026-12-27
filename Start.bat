@echo off
rem Windows: double-click this file.
cd /d "%~dp0"
set "PORT=8765"
if exist .env for /f "tokens=2 delims==" %%p in ('findstr /b "PORT=" .env') do set "PORT=%%p"
if not exist .venv\Scripts\python.exe py -3.12 -m venv .venv || python -m venv .venv
.venv\Scripts\python -c "import flask,pymupdf,rank_bm25,onnxruntime,requests,tokenizers" 2>nul || .venv\Scripts\python -m pip install -r requirements.txt || (pause & exit /b 1)
start "" cmd /c "timeout /t 8 >nul & start http://127.0.0.1:%PORT%"
.venv\Scripts\python app.py
pause
