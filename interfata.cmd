@echo off
rem Demonstratorul OOVIRI: fereastra in care muti obiectul si compari modelele si rutele de vot.
cd /d "%~dp0"
.venv\Scripts\python.exe -X utf8 -m ooviri gui %*
