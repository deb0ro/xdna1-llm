@echo off
rem Double-click: open the XDNA1 chat window (starts the NPU server if it is not running).
start "" /min powershell -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File "%~dp0launch_chat.ps1" %*
