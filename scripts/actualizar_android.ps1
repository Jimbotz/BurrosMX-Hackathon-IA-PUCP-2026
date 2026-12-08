
param(
    [switch]$Instalar
)

$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot

Set-Location $root

if (!$env:JAVA_HOME -or !(Test-Path "$env:JAVA_HOME\bin\javac.exe")) {
    throw "Configura JAVA_HOME con la ruta de tu JDK 21."
}

if (!$env:ANDROID_HOME) {
    $env:ANDROID_HOME = "$env:LOCALAPPDATA\Android\Sdk"
}

if (!(Test-Path "$env:ANDROID_HOME\platform-tools\adb.exe")) {
    throw "No se encontro Android SDK Platform-Tools."
}

$env:Path = "$env:JAVA_HOME\bin;$env:ANDROID_HOME\platform-tools;$env:Path"

function Verificar-Resultado {
    param([string]$Etapa)

    if ($LASTEXITCODE -ne 0) {
        throw "Error durante: $Etapa"
    }
}

Write-Host "1. Preparando recursos web..." -ForegroundColor Cyan

python scripts/preparar_android.py
Verificar-Resultado "Empaquetado web"

Write-Host "2. Sincronizando Capacitor..." -ForegroundColor Cyan

npx cap sync android
Verificar-Resultado "Sincronizacion"

Write-Host "3. Compilando Android..." -ForegroundColor Cyan

Push-Location android

try {
    .\gradlew.bat assembleDebug
    Verificar-Resultado "Compilacion Android"
}
finally {
    Pop-Location
}

$apk = "android/app/build/outputs/apk/debug/app-debug.apk"

if (!(Test-Path $apk)) {
    throw "No se encontro la APK"
}

$size = [math]::Round((Get-Item $apk).Length / 1MB, 2)

Write-Host "APK generada: $size MiB" -ForegroundColor Green

if ($Instalar) {

    $estado = adb -e get-state 2>$null

    if ($estado -ne "device") {
        throw "El emulador no esta conectado mediante ADB"
    }

    Write-Host "4. Actualizando el emulador..." -ForegroundColor Cyan

    adb -e install -r $apk
    Verificar-Resultado "Instalacion"

    adb -e shell am force-stop com.burrosmx.andesguard
    Verificar-Resultado "Detener aplicacion"

    adb -e shell am start -n com.burrosmx.andesguard/.MainActivity
    Verificar-Resultado "Iniciar aplicacion"
}

Write-Host "Proceso completado correctamente." -ForegroundColor Green
