[CmdletBinding()]
param(
    [string]$Server = 'connect.bjb1.seetacloud.com',
    [int]$Port = 20994,
    [string]$User = 'root',
    [string]$RunDirectory = '/root/autodl-tmp/macbert_large_500/runs/large_seed42_20261127_102047_autodl',
    [int]$PollSeconds = 30,
    [switch]$CheckOnly,
    [switch]$NoPopup
)
$ErrorActionPreference = 'Stop'
if ($Server -notmatch '^[A-Za-z0-9.-]+$' -or $User -notmatch '^[A-Za-z0-9_-]+$' -or
    $RunDirectory -notmatch '^/[A-Za-z0-9_./-]+$' -or $Port -lt 1 -or $Port -gt 65535 -or
    $PollSeconds -lt 5 -or $PollSeconds -gt 300) {
    throw 'Invalid SSH connection or watcher parameters.'
}
$sshClient = Get-Command ssh -ErrorAction Stop
$watcherFile = Join-Path $PSScriptRoot 'watch_epoch1.py'
$watcherCode = [System.IO.File]::ReadAllText($watcherFile, [System.Text.Encoding]::UTF8)
$remoteCommand = "python -u - --run-dir '$RunDirectory' --poll-seconds $PollSeconds"
if ($CheckOnly) {
    Add-Type -AssemblyName System.Windows.Forms
    Write-Output 'LOCAL_WATCHER_READY; SSH and Windows popup API available; no connection or popup opened.'
    Write-Output "Target: ${User}@${Server}:$Port"
    Write-Output "Remote: $remoteCommand"
    exit 0
}
Write-Host 'Keep this PowerShell window open and the PC awake/online. Enter the AutoDL SSH password when asked.'
Write-Host 'This watcher only reads status files. Closing it does not stop training.'
$completed = $false
$savedOutputEncoding = $OutputEncoding
try {
    $OutputEncoding = New-Object System.Text.UTF8Encoding($false)
    $watcherCode | & $sshClient.Source -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -p $Port "${User}@${Server}" $remoteCommand |
        ForEach-Object {
            $line = [string]$_
            Write-Host $line
            if ($line.Trim() -eq 'EPOCH1_COMPLETE_VERIFIED') { $completed = $true }
        }
    $monitorExit = $LASTEXITCODE
} finally {
    $OutputEncoding = $savedOutputEncoding
}
if ($monitorExit -ne 0 -or -not $completed) {
    Write-Warning 'Watcher disconnected or failed; training completion has NOT been confirmed. Check AutoDL.'
    exit 1
}
Write-Host 'EPOCH1_COMPLETE_VERIFIED: training, full dev evaluation, model export and resume checkpoint are saved.'
if (-not $NoPopup) {
    Add-Type -AssemblyName System.Windows.Forms
    [System.Media.SystemSounds]::Exclamation.Play()
    [void][System.Windows.Forms.MessageBox]::Show(
        'MacBERT epoch 1, full dev evaluation, model export and resume checkpoint are complete. Check the report before starting epoch 2.',
        'MacBERT - Epoch 1 complete',
        [System.Windows.Forms.MessageBoxButtons]::OK,
        [System.Windows.Forms.MessageBoxIcon]::Information
    )
}
