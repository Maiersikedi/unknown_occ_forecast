@echo off
rem 启动 CARLA 窗口模式（会先杀掉旧的 CARLA 进程，避免多个实例抢端口 2000）
echo stopping old CARLA...
taskkill /F /IM CarlaUE4.exe >nul 2>&1
taskkill /F /IM CarlaUE4-Win64-Shipping.exe >nul 2>&1
timeout /t 2 /nobreak >nul
echo starting CARLA windowed (wait 60-90s for the window)...
start "" "C:\carla\CarlaUE4.exe" -windowed -ResX=1280 -ResY=720 -quality-level=Medium
echo started.
