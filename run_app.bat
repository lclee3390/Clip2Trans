@echo off
REM 進入當前批次檔所在的目錄
cd /d "%~dp0"

REM 啟動虛擬環境
call venv\Scripts\activate

REM 執行 Python 主程式
python main.py

REM 程式結束後保留視窗（可選）
pause
