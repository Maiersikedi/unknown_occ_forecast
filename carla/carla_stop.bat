@echo off
taskkill /F /IM CarlaUE4.exe >nul 2>&1
taskkill /F /IM CarlaUE4-Win64-Shipping.exe >nul 2>&1
echo CARLA stopped.
