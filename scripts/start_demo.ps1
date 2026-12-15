<#
.SYNOPSIS
  Start the canteen-dish web demo and print every URL others can use.
.DESCRIPTION
  Binds 0.0.0.0 so phones/laptops on the same Wi-Fi can open the page.
  Usage:
      powershell -ExecutionPolicy Bypass -File scripts\start_demo.ps1
      powershell -ExecutionPolicy Bypass -File scripts\start_demo.ps1 -Port 8080 -Open
#>
param(
    [int]$Port = 8000,
    [string]$BindAddress = "0.0.0.0",
    [string]$Ckpt = "results/runs/resnet18_last_stage_aug_f101n/best.pt",
    [string]$MixedCkpt = "results/runs/resnet18_multilabel_plate41_tray2/best.pt",
    [string]$WideCkpt = "results/runs/resnet18_food101_cn116/best.pt",
    [switch]$NoEnsemble,
    [switch]$Open,
    [switch]$NoFirewallCheck
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    $python = Join-Path (Split-Path -Parent $root) ".venv\Scripts\python.exe"
}
if (-not (Test-Path $python)) { throw "Python venv not found; see README section 2" }

$ckptPath = if ([System.IO.Path]::IsPathRooted($Ckpt)) { $Ckpt } else { Join-Path $root $Ckpt }
if (-not (Test-Path $ckptPath)) { throw "Checkpoint not found: $ckptPath" }

$env:FOODCLS_CKPT = $ckptPath
$mixedPath = if ([System.IO.Path]::IsPathRooted($MixedCkpt)) { $MixedCkpt } else { Join-Path $root $MixedCkpt }
if (Test-Path $mixedPath) {
    $env:FOODCLS_MIXED_CKPT = $mixedPath
} else {
    Write-Host "  Mixed-plate model not found; the mixed tab stays disabled." -ForegroundColor DarkGray
}
$widePath = if ([System.IO.Path]::IsPathRooted($WideCkpt)) { $WideCkpt } else { Join-Path $root $WideCkpt }
if (Test-Path $widePath) {
    $env:FOODCLS_WIDE_CKPT = $widePath
} else {
    Write-Host "  116-class model not found; that tab stays disabled." -ForegroundColor DarkGray
}
# The single-dish tab averages five Food-101N runs (results/tables/ensemble_calibration.json,
# temperature 0.63).  -NoEnsemble falls back to the one checkpoint above: four fewer
# 42 MiB files to load, useful on a laptop that has to start the demo in a hurry.
if ($NoEnsemble) {
    $env:FOODCLS_ENSEMBLE = "0"
    Write-Host "  Ensemble disabled; serving the single checkpoint only." -ForegroundColor DarkGray
} else {
    $env:FOODCLS_ENSEMBLE = "1"
}
$env:FOODCLS_HOST = $BindAddress
$env:PORT = "$Port"

Write-Host ""
Write-Host "  Server starting - the address to share is printed below." -ForegroundColor Cyan
Write-Host "  Keep this window open while others use the page (Ctrl+C to stop)." -ForegroundColor Yellow
Write-Host ""

if (-not $NoFirewallCheck) {
    $rule = Get-NetFirewallRule -DisplayName "FoodDemo $Port" -ErrorAction SilentlyContinue
    if (-not $rule) {
        Write-Host "  If a phone cannot open the page, run once in an ADMIN PowerShell:" -ForegroundColor Yellow
        Write-Host "    New-NetFirewallRule -DisplayName 'FoodDemo $Port' -Direction Inbound -Protocol TCP -LocalPort $Port -Action Allow"
        Write-Host ""
    }
}

if ($Open) { Start-Process "http://127.0.0.1:$Port" }
Push-Location (Join-Path $root "src")
try {
    & $python -m foodcls.app
} finally {
    Pop-Location
}
