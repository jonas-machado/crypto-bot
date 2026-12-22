param(
    [Parameter(Mandatory = $true)]
    [string]$BackupFile,
    [Parameter(Mandatory = $true)]
    [ValidateSet("cripta", "cryptobot")]
    [string]$Database,
    [string]$ContainerName = "cryptobot_postgres",
    [string]$PgUser = "cryptobot"
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path $BackupFile)) {
    throw "Arquivo de backup nao encontrado: $BackupFile"
}

Write-Host "[CRIPTA RESTORE] Restaurando '$BackupFile' no banco '$Database'..." -ForegroundColor Yellow

$psi = New-Object System.Diagnostics.ProcessStartInfo
$psi.FileName = "docker"
$psi.Arguments = "exec -i $ContainerName sh -c `"gunzip | psql -U $PgUser -d $Database`""
$psi.RedirectStandardInput = $true
$psi.RedirectStandardOutput = $true
$psi.RedirectStandardError = $true
$psi.UseShellExecute = $false
$psi.CreateNoWindow = $true

$proc = New-Object System.Diagnostics.Process
$proc.StartInfo = $psi
[void]$proc.Start()

$fs = [System.IO.File]::OpenRead((Resolve-Path $BackupFile).Path)
try {
    $fs.CopyTo($proc.StandardInput.BaseStream)
} finally {
    $fs.Close()
    $proc.StandardInput.Close()
}

$stdout = $proc.StandardOutput.ReadToEnd()
$stderr = $proc.StandardError.ReadToEnd()
$proc.WaitForExit()

if ($proc.ExitCode -ne 0) {
    throw "Erro ao restaurar '$Database': $stderr"
}

Write-Host "[CRIPTA RESTORE] Restauracao concluida com sucesso em '$Database'." -ForegroundColor Green
