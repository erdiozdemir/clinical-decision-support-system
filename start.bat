@echo off
cd /d "%~dp0"
echo Starting Clinical Decision Support System...
echo.
echo Open in browser:  http://localhost:8000
echo API docs:         http://localhost:8000/docs
echo.
".venv\Scripts\python.exe" -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
pause
