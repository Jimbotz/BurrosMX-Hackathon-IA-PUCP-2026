param([double]$HorasCV=8,[double]$HorasFull=4,[int]$MaxBatch=32,[int]$CpuThreads=8,[int]$GpuThreads=3,[switch]$SinPre,[switch]$SoloCV)
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$py=Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (!(Test-Path $py)) {throw 'Falta .venv\Scripts\python.exe'}
New-Item -ItemType Directory -Force 'train/runs' | Out-Null
function Run-Step([string[]]$arguments) {
    Write-Host "`n>>> $($arguments -join ' ')" -ForegroundColor Cyan
    & $py @arguments
    if ($LASTEXITCODE -ne 0) {throw "Falló: $($arguments -join ' ') (código $LASTEXITCODE)"}
}
if (!(Test-Path 'train/runs/pesos_ronda2.json')) {throw 'Falta respaldo pesos_ronda2.json de R2'}
if (!$SinPre) {
    Run-Step @('-u','train/adaptativo_r3.py','--tag','r3_pre')
    Run-Step @('-u','train/adaptativo_r3.py','--submission','train/runs/r3_pre_plan.json')
}
Run-Step @('-u','train/ronda3.py','--hours',"$HorasCV",'--max-batch',"$MaxBatch",'--cpu-threads',"$CpuThreads",'--gpu-threads',"$GpuThreads")
Run-Step @('train/resumen_noche.py')
Run-Step @('-u','train/adaptativo_r3.py','--include-r3','--tag','r3_final')
if (!$SoloCV) {
    Run-Step @('-u','train/ronda3.py','--mode','full','--plan','train/runs/r3_final_plan.json','--hours',"$HorasFull",'--max-batch',"$MaxBatch",'--cpu-threads',"$CpuThreads",'--gpu-threads',"$GpuThreads")
    Run-Step @('-u','train/adaptativo_r3.py','--submission','train/runs/r3_final_plan.json')
}
Write-Host 'Ronda 3: revisar reportes y CSV. No se envía nada a Kaggle automáticamente.' -ForegroundColor Green
