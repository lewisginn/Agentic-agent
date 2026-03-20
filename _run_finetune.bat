@echo off
title LocalAgent — Fine-Tuning
cd /d "C:\Users\lewis\source\repos\AI projects\Agentic Agent\LocalAgent"
echo Starting fine-tuning with python.exe...
echo.
"C:\Users\lewis\source\repos\AI projects\Agentic Agent\LocalAgent\.venv_train\Scripts\python.exe" training\finetune.py
echo.
echo Fine-tuning finished.  Press any key to close.
pause > nul
