@echo off
REM ── SIPPY Web: Stop backend + frontend and free ports ──

echo [SIPPY] Stopping processes on port 8000...
for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":8000.*LISTENING"') do (
    taskkill /PID %%a /F >nul 2>&1
)

echo [SIPPY] Stopping processes on port 5173...
for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":5173.*LISTENING"') do (
    taskkill /PID %%a /F >nul 2>&1
)

echo [SIPPY] All services stopped and ports cleared.
