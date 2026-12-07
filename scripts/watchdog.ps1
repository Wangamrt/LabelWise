# Canh chừng bộ nhớ (01/12): tránh treo máy khi chạy dài. Mỗi 20 giây đo bộ nhớ ảo (commit) còn trống.
#   < 3,0 GB và đang chạy Qwen 3B (A11 / --aux-cpu)  -> dừng riêng tiến trình đó (các bước sau vẫn chạy)
#   < 1,5 GB bất kỳ lúc nào                          -> dừng tiến trình python tốn bộ nhớ nhất (mọi bước chạy lại được)
# Ghi log: results/log_watchdog.txt (trạng thái mỗi 5 phút + mọi lần can thiệp).
# Chạy: powershell -NoProfile -ExecutionPolicy Bypass -File scripts/watchdog.ps1
$Log = Join-Path $PSScriptRoot "..\results\log_watchdog.txt"
function Write-Log($msg) { "[{0}] {1}" -f (Get-Date -Format "HH:mm:ss"), $msg | Out-File -FilePath $Log -Append -Encoding utf8 }
Write-Log "bắt đầu canh chừng (ngưỡng: 3,0 GB cho Qwen 3B; 1,5 GB cho mọi tiến trình)"
$i = 0
while ($true) {
    $o = Get-CimInstance Win32_OperatingSystem
    $free = $o.FreeVirtualMemory / 1MB
    $py = Get-CimInstance Win32_Process -Filter "Name='python.exe'"
    if ($free -lt 3.0) {
        foreach ($p in $py) {
            if ($p.CommandLine -match "qwen2\.5-3b|--aux-cpu|--only A11") {
                Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue
                Write-Log ("CAN THIỆP: bộ nhớ ảo còn {0:N1} GB -> dừng Qwen 3B (pid {1})" -f $free, $p.ProcessId)
            }
        }
    }
    if ($free -lt 1.5) {
        $big = Get-Process python -ErrorAction SilentlyContinue | Sort-Object PagedMemorySize64 -Descending | Select-Object -First 1
        if ($big) {
            $cmd = ($py | Where-Object { $_.ProcessId -eq $big.Id }).CommandLine
            Stop-Process -Id $big.Id -Force -ErrorAction SilentlyContinue
            Write-Log ("CAN THIỆP KHẨN: bộ nhớ ảo còn {0:N1} GB -> dừng pid {1} ({2:N1} GB): {3}" -f $free, $big.Id, ($big.PagedMemorySize64 / 1GB), $cmd)
        }
    }
    if ($i % 15 -eq 0) {
        $top = Get-Process python -ErrorAction SilentlyContinue | Sort-Object PagedMemorySize64 -Descending | Select-Object -First 1
        Write-Log ("RAM trống {0:N1} GB | bộ nhớ ảo trống {1:N1} GB | python lớn nhất {2:N1} GB | ổ C trống {3:N1} GB" -f `
            ($o.FreePhysicalMemory / 1MB), $free, ($(if ($top) { $top.PagedMemorySize64 / 1GB } else { 0 })), ((Get-PSDrive C).Free / 1GB))
    }
    $i++
    Start-Sleep -Seconds 20
}
