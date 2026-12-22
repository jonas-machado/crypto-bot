param(
    [string]$BackupDir = "$env:USERPROFILE\Backups\Cripta",
    [int]$KeepDays = 14,
    [string]$ContainerName = "cryptobot_postgres",
    [string]$PgUser = "cryptobot"
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path $BackupDir)) {
    New-Item -ItemType Directory -Path $BackupDir -Force | Out-Null
}

$stamp = Get-Date -Format "yyyy-MM-dd_HH-mm-ss"
$databases = @("cripta", "cryptobot")

Write-Host "[CRIPTA BACKUP] Iniciando backup em $BackupDir ($stamp)..." -ForegroundColor Cyan

foreach ($db in $databases) {
    $outFile = Join-Path $BackupDir "${db}_${stamp}.sql.gz"
    $cmd = "pg_dump -U $PgUser -d $db --clean --if-exists --no-owner | gzip -9"

    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = "docker"
    $psi.Arguments = "exec $ContainerName sh -c `"$cmd`""
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.UseShellExecute = $false
    $psi.CreateNoWindow = $true

    $proc = New-Object System.Diagnostics.Process
    $proc.StartInfo = $psi
    [void]$proc.Start()

    $fs = [System.IO.File]::OpenWrite($outFile)
    try {
        $proc.StandardOutput.BaseStream.CopyTo($fs)
    } finally {
        $fs.Close()
    }

    $stderr = $proc.StandardError.ReadToEnd()
    $proc.WaitForExit()

    if ($proc.ExitCode -ne 0) {
        Remove-Item $outFile -Force -ErrorAction SilentlyContinue
        throw "Falha ao exportar banco '$db': $stderr"
    }

    $sizeKb = [Math]::Round((Get-Item $outFile).Length / 1KB, 2)
    Write-Host "  [OK] $db -> $outFile ($sizeKb KB)" -ForegroundColor Green
}

# Remove backups mais antigos que $KeepDays dias
$cutoff = (Get-Date).AddDays(-$KeepDays)
$oldFiles = Get-ChildItem -Path $BackupDir -Filter "*.sql.gz" | Where-Object { $_.LastWriteTime -lt $cutoff }
foreach ($f in $oldFiles) {
    Remove-Item $f.FullName -Force
    Write-Host "  [CLEAN] Removido backup antigo: $($f.Name)" -ForegroundColor DarkGray
}

Write-Host "[CRIPTA BACKUP] Concluido com sucesso." -ForegroundColor Cyan
