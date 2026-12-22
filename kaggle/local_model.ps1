<#  The small stand-in model for local runs of the whole agent (eval/local_agent.py).
    local_model.ps1 start | stop | status
    Qwen3.5-9B with vision, 4 bit, about 7 GB on the card. Book the card first: D:\Dev\Derakus\gpu-booking\gpu.ps1
    Only listens on this PC. "stop" ends only the server this script started.  #>
param([ValidateSet('start', 'stop', 'status')][string]$Do = 'status', [int]$Ctx = 32768, [int]$Port = 8001, [int]$Think = 450)
$models = 'S:\src\Pavogani\kaggle-data\local-model'
$server = 'D:\Dev\llama-cpp\build-cuda\bin\llama-server.exe'
$pidFile = "$models\server.pid"
function Get-Ours {
    if (-not (Test-Path $pidFile)) { return }
    Get-CimInstance Win32_Process -Filter "ProcessId=$([int](Get-Content $pidFile))" |
        Where-Object { $_.Name -eq 'llama-server.exe' -and $_.CommandLine -like "*$models*" }
}
$ours = Get-Ours
if ($Do -eq 'start') {
    if ($ours) { "already running, process $($ours.ProcessId)"; return }
    if (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) { throw "port $Port is in use by another program" }
    $a = "-m `"$models\qwen3.5-9b-Q4_K_M.gguf`" --mmproj `"$models\mmproj-qwen3.5-9b-f16.gguf`" --alias flashnext --host 127.0.0.1 --port $Port " +
         "-ngl 99 -c $Ctx -np 3 --kv-unified -ctk q8_0 -ctv q8_0 -fa on --cache-ram 2048 --dry-multiplier 0.4 --dry-allowed-length 24 --jinja --reasoning-format deepseek --reasoning-budget $Think --log-file `"$models\server.log`""
    # through WMI, so an app update does not end it
    $p = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = "`"$server`" $a"; CurrentDirectory = $models
        ProcessStartupInformation = (New-CimInstance -ClassName Win32_ProcessStartup -Property @{ ShowWindow = [uint16]0 } -ClientOnly) }
    if ($p.ReturnValue) { throw "could not start: $($p.ReturnValue)" }
    Set-Content $pidFile $p.ProcessId
    foreach ($i in 1..90) {
        Start-Sleep 1
        if (-not (Get-Ours)) { throw "the server ended, see $models\server.log" }
        try { if ((Invoke-WebRequest "http://127.0.0.1:$Port/health" -TimeoutSec 2).StatusCode -eq 200) { "ready after $i s, process $($p.ProcessId)"; return } } catch {}
    }
    throw 'not ready after 90 s'
}
elseif ($Do -eq 'stop') { if ($ours) { Stop-Process -Id $ours.ProcessId; Remove-Item $pidFile; 'stopped' } else { 'not running' } }
else { if ($ours) { "running, process $($ours.ProcessId)" } else { 'not running' } }
