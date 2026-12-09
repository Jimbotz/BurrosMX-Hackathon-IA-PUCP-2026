param([switch]$PrepareOnly)
$ErrorActionPreference = 'Stop'
$Root = 'C:\Proyectos\BurrosMX-ML'
$AWS = 'C:\Proyectos\BurrosMX-AWS'
$Repo = "$env:USERPROFILE\OneDrive\Documentos\PERU\BurrosMX-Hackathon-IA-PUCP-2026"
$Downloads = "$env:USERPROFILE\Downloads"
$py = "$Repo\.venv\Scripts\python.exe"
$Package = Split-Path -Parent $PSScriptRoot
$Out = "$Root\ENTREGA_FINAL_VALIDACION"
& $py -u "$Package\tools\prepare_final.py" --ml $Root --aws $AWS --repo $Repo --downloads $Downloads --out $Out
if ($LASTEXITCODE -ne 0) { throw 'Preparation failed; see exact missing file or hash in output.' }
if (-not $PrepareOnly) {
  & $py -u "$Package\train\reproducibility\fusion41_engine.py" --weights "$Out\weights" --assets "$Out\assets" --data "$Root\data" --references "$Out\references" --output "$Out\replay" --device cuda
  $code = $LASTEXITCODE
  explorer.exe $Out
  if ($code -ne 0) { throw "Replay needs review; exit $code. See replay\full_replay_report.json or the console." }
}
explorer.exe $Out
