@echo off
REM ── SIPPY Web: Start backend + frontend ──
REM Kills any existing processes on ports 8000 and 5173 first, then starts both.

echo [SIPPY] Clearing ports 8000 and 5173...
call "%~dp0stop.bat" >nul 2>&1

echo [SIPPY] Starting backend (port 8000)...
start "SIPPY-Backend" cmd /c "cd /d %~dp0 && python -m uvicorn web.backend.main:app --host 0.0.0.0 --port 8000 --reload"

echo [SIPPY] Starting frontend (port 5173)...
start "SIPPY-Frontend" cmd /c "cd /d %~dp0web\frontend && npm run dev"

timeout /t 3 /nobreak >nul
echo.
echo [SIPPY] Both services started:
echo   Backend:  http://localhost:8000
echo   Frontend: http://localhost:5173
echo.
echo Run stop.bat to shut everything down.
