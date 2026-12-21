$r = 'C:\Users\Nazeli\EEG_work\EEG-BrainAge-GroupedCV'
$py = 'C:\Users\Nazeli\EEG_work\.venv\Scripts\python.exe'
$prog = "$r\runs_grouped\progress_stft_nlp.txt"
function Test-Done($f, $pat) { (Test-Path $f) -and (Select-String -Path $f -Pattern $pat -Quiet) }
while (-not ((Test-Done "$r\runs_grouped\mel\progress.txt" 'END resnet18_frozen') -and (Test-Done "$r\preprocessing\images\stft\step1.log" '^DONE') -and (Test-Done "$r\preprocessing\nlp\step1.log" '^DONE'))) { Start-Sleep 60 }
$env:PYTHONIOENCODING = 'utf-8'
foreach ($m in 'stft\manual_cnn','stft\resnet18_finetuned','stft\resnet18_frozen','nlp\lstm','nlp\gru','nlp\mlp','nlp\cnn1d','nlp\transformer') {
  "$(Get-Date -Format s) START $m" | Add-Content $prog
  Set-Location "$r\runs_grouped\$m"
  & cmd /c "`"$py`" run.py > train.log 2>&1"
  "$(Get-Date -Format s) END $m exit=$LASTEXITCODE" | Add-Content $prog
}
