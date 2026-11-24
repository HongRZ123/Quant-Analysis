[CmdletBinding()]
param(
    [ValidateSet('expanded','baseline')][string]$Version='expanded',
    [string]$Python='python',
    [string]$Bundle="$HOME\.rqalpha-plus\bundle\indexes.h5",
    [string]$OldBundle="$HOME\.rqalpha\bundle\indexes.h5",
    [string]$Industry="$PSScriptRoot\..\..\data\citics_2019",
    [switch]$WithoutStockProxy,
    [switch]$DryRun
)
$ErrorActionPreference='Stop'
$localConfig = Join-Path $PSScriptRoot 'private\inputs.json'
if (Test-Path -LiteralPath $localConfig -PathType Leaf) {
    $localInputs = Get-Content -LiteralPath $localConfig -Raw -Encoding UTF8 | ConvertFrom-Json
    if (!$PSBoundParameters.ContainsKey('OldBundle') -and $localInputs.old_bundle) { $OldBundle = $localInputs.old_bundle }
    if (!$PSBoundParameters.ContainsKey('Industry') -and $localInputs.industry) { $Industry = $localInputs.industry }
}
$work = Join-Path $PSScriptRoot $Version
$entry = (Get-Item -LiteralPath (Join-Path $work 'reproduce.py')).FullName
$Bundle = (Get-Item -LiteralPath $Bundle).FullName
$OldBundle = (Get-Item -LiteralPath $OldBundle).FullName
if ($Version -eq 'expanded') {
    Get-Item -LiteralPath (Join-Path $work 'inputs\sw2021_tushare_catalog.html') | Out-Null
    if (!$WithoutStockProxy) { $Industry = (Get-Item -LiteralPath $Industry).FullName }
    $jobArgs = @('--bundle',$Bundle,'--old',$OldBundle,'--industry',$Industry)
    if ($WithoutStockProxy) {$jobArgs += '--without-stock-proxy'}
} else {
    Get-Item -LiteralPath (Join-Path $work 'minute_server_aggregate.json') | Out-Null
    $jobArgs = @('--bundle',$Bundle,'--old-bundle',$OldBundle)
}
if ($DryRun) { Write-Output "Analysis directory: $work"; return }
$saved=@{}
foreach ($key in @('TMP','TEMP','MPLCONFIGDIR','PYTHONDONTWRITEBYTECODE')) {$saved[$key]=[Environment]::GetEnvironmentVariable($key,'Process')}
Push-Location -LiteralPath $work
try {
    $env:TMP=$work; $env:TEMP=$work; $env:MPLCONFIGDIR=$work; $env:PYTHONDONTWRITEBYTECODE='1'
    & $Python $entry @jobArgs
    if ($LASTEXITCODE -ne 0) {throw "Analysis failed with exit code $LASTEXITCODE"}
} finally {
    Pop-Location
    foreach ($key in $saved.Keys) {[Environment]::SetEnvironmentVariable($key,$saved[$key],'Process')}
}
Write-Output "Recomputed results: $work"
