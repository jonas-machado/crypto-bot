param(
    [string]$BackupDir = "$env:USERPROFILE\Backups\Cripta",
    [string]$Time = "03:00"
)

$ErrorActionPreference = "Stop"

$scriptPath = Join-Path $PSScriptRoot "backup-postgres.ps1"
if (-not (Test-Path $scriptPath)) {
    throw "Script nao encontrado em: $scriptPath"
}

$taskName = "CriptaDailyPostgresBackup"
$action = New-ScheduledTaskAction `
    -Execute "powershell.exe" `
    -Argument "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$scriptPath`" -BackupDir `"$BackupDir`""

$triggerDaily = New-ScheduledTaskTrigger -Daily -At $Time
$settings = New-ScheduledTaskSettingsSet `
    -StartWhenAvailable `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries

Register-ScheduledTask `
    -TaskName $taskName `
    -Action $action `
    -Trigger $triggerDaily `
    -Settings $settings `
    -Description "Backup diario compactado (.sql.gz) dos bancos PostgreSQL da Cripta e CryptoBot." `
    -Force | Out-Null

Write-Host "[OK] Tarefa '$taskName' agendada diariamente as $Time (StartWhenAvailable ativo)." -ForegroundColor Green
Write-Host "     Destino dos backups: $BackupDir" -ForegroundColor Cyan
