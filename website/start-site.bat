@echo off
rem Serves this folder at http://localhost:8137 and opens it in your browser.
rem Double-click this file to start. Close this window (or press Ctrl+C) to stop.
rem Only this computer can reach it: it listens on 127.0.0.1, not on the network.
cd /d "%~dp0"
title Evan Saksa site - http://localhost:8137
echo.
echo   Site running at http://localhost:8137
echo   Close this window to stop it.
echo.
start "" "http://localhost:8137"
python -m http.server 8137 --bind 127.0.0.1
if errorlevel 1 (
  echo.
  echo   Could not start. Either Python is missing, or the site is already
  echo   running in another window. If it is, the browser tab just opened works.
  pause
)
