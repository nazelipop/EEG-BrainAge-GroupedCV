@echo off
set PYTHONIOENCODING=utf-8
set PY=C:\Users\Nazeli\EEG_work\.venv\Scripts\python.exe
for %%M in (manual_cnn resnet18_finetuned resnet18_frozen) do (
  echo %date% %time% START %%M >> C:\Users\Nazeli\EEG_work\EEG-BrainAge-GroupedCV\runs_grouped\mel\progress.txt
  cd /d C:\Users\Nazeli\EEG_work\EEG-BrainAge-GroupedCV\runs_grouped\mel\%%M
  "%PY%" run.py > train.log 2>&1
  echo %date% %time% END %%M exit=%errorlevel% >> C:\Users\Nazeli\EEG_work\EEG-BrainAge-GroupedCV\runs_grouped\mel\progress.txt
)
