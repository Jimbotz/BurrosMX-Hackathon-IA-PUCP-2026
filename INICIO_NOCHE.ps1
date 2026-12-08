param([double]$Horas=10,[int]$Batch=8,[int]$HilosCPU=8,[switch]$SoloCPU)
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$python='python'
if(Test-Path '.venv\Scripts\python.exe'){$python='.venv\Scripts\python.exe'}
New-Item -ItemType Directory -Force 'train\runs' | Out-Null
& $python train/preflight_noche.py
if($LASTEXITCODE -ne 0){throw 'Falló preflight'}
$arglist=@('-u','train/noche.py','--hours',"$Horas",'--batch',"$Batch",'--cpu-threads',"$HilosCPU")
if($SoloCPU){$arglist+='--cpu-only'}
& $python @arglist | Tee-Object -FilePath 'train\runs\noche_global.log' -Append
if($LASTEXITCODE -ne 0){throw 'Falló orquestador'}
& $python train/resumen_noche.py
