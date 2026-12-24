param([switch]$CopyPassword)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$folder = Join-Path $env:LOCALAPPDATA 'ReplicaAI'
$null = New-Item -ItemType Directory -Path $folder -Force
$key = Join-Path $folder 'workspace.dpapi'
if (!(Test-Path -LiteralPath $key)) {
    $bytes = New-Object byte[] 36
    $rng = [System.Security.Cryptography.RandomNumberGenerator]::Create()
    $rng.GetBytes($bytes)
    $rng.Dispose()
    $secret = ConvertTo-SecureString ([Convert]::ToBase64String($bytes)) -AsPlainText -Force
    ConvertFrom-SecureString $secret | Set-Content -LiteralPath $key -Encoding ASCII -NoNewline
}
$credential = New-Object System.Management.Automation.PSCredential('researcher', (Get-Content -Raw -LiteralPath $key | ConvertTo-SecureString))
if ($CopyPassword) {
    Set-Clipboard -Value $credential.GetNetworkCredential().Password
    Write-Host 'Password copied. Use researcher at http://127.0.0.1:8080 and clear the clipboard after signing in.'
    return
}
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (!(Test-Path -LiteralPath $python)) {
    python -m venv .venv
    if ($LASTEXITCODE) { throw 'Python 3.12 is required.' }
}
& $python -m pip install --disable-pip-version-check -q -r requirements-production.txt
if ($LASTEXITCODE) { throw 'Dependency installation failed.' }
$env:REPLICA_PASSWORD = $credential.GetNetworkCredential().Password
$env:REPLICA_HOSTS = 'localhost,127.0.0.1'
$env:REPLICA_CONTAINER = '0'
$env:PORT = '8080'
try { & $python production.py }
finally { Remove-Item Env:REPLICA_PASSWORD -ErrorAction SilentlyContinue }
