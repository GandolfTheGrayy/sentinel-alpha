# Registers a Windows Scheduled Task "Sentinel" that starts the engine at logon, restarts it if it exits, and
# checks every 10 minutes that it is running (the task ignores the check while an instance is running, so the
# watchdog never starts a second engine). Re-run after editing to update the registered task.
# Run from an elevated PowerShell:  powershell -ExecutionPolicy Bypass -File scripts\install_task.ps1
$root = Split-Path -Parent $PSScriptRoot
$runner = Join-Path $root "scripts\run.ps1"
$action = New-ScheduledTaskAction -Execute "powershell.exe" -Argument "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$runner`" run" -WorkingDirectory $root
$logon = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
$watchdog = New-ScheduledTaskTrigger -Once -At (Get-Date).Date -RepetitionInterval (New-TimeSpan -Minutes 10)
$settings = New-ScheduledTaskSettingsSet -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1) -ExecutionTimeLimit (New-TimeSpan -Days 3650) -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew
Register-ScheduledTask -TaskName "Sentinel" -Action $action -Trigger @($logon, $watchdog) -Settings $settings -Description "Sentinel v2 trading lab" -Force | Out-Null
Start-ScheduledTask -TaskName "Sentinel"
Write-Host "Task 'Sentinel' registered and started. Dashboard: http://127.0.0.1:8787  Logs: $root\logs"
