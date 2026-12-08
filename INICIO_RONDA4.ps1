param([double]$HorasCV=6,[double]$HorasFull=3,[int]$MaxBatch=8,[int]$CpuThreads=6,[int]$GpuThreads=3,[switch]$SinCorrector)
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$py=Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (!(Test-Path $py)) {throw 'Falta entorno .venv'}
New-Item -ItemType Directory -Force 'train/runs' | Out-Null
function Run-Step([string[]]$arguments) {
 Write-Host "`n>>> $($arguments -join ' ')" -ForegroundColor Cyan
 & $py @arguments
 if ($LASTEXITCODE -ne 0) {throw "Fallo: $($arguments -join ' ')"}
}
if (!(Test-Path 'train/runs/r3_final_plan.json')) {throw 'Falta R3'}
$cpu=$null
if (!$SinCorrector) {
 $cpu=Start-Process -FilePath $py -ArgumentList @('-u','train/corrector_r4.py','--threads',"$CpuThreads") -WorkingDirectory $PSScriptRoot -RedirectStandardOutput 'train/runs/r4_corrector_stdout.log' -RedirectStandardError 'train/runs/r4_corrector_stderr.log' -PassThru -NoNewWindow
}
Run-Step @('-u','train/ronda4.py','--gpu-only','--hours',"$HorasCV",'--max-batch',"$MaxBatch",'--gpu-threads',"$GpuThreads")
if ($cpu) { $cpu.WaitForExit(); $cpu.Refresh(); if ($cpu.ExitCode -ne 0) {Write-Warning 'Corrector fallo: revisar r4_corrector_stderr.log; se conserva la cola GPU.'} }
Run-Step @('train/resumen_noche.py')
Run-Step @('-u','train/adaptativo_r4.py','--include-r3','--tag','r4_final')
Run-Step @('-u','train/ronda4.py','--mode','full','--plan','train/runs/r4_final_plan.json','--hours',"$HorasFull",'--max-batch',"$MaxBatch",'--gpu-threads',"$GpuThreads",'--cpu-threads',"$CpuThreads")
Run-Step @('-u','train/adaptativo_r4.py','--submission','train/runs/r4_final_plan.json')
Write-Host 'R4 finalizada; verificar reportes, archivos y DONE. No se sube nada automaticamente.'
