# Start Undertone on this laptop and share it with a public https link.
#
#   powershell -ExecutionPolicy Bypass -File share.ps1
#
# The link (https://<random words>.trycloudflare.com) comes from a Cloudflare
# quick tunnel: free, no account. It works while this window stays open and
# the laptop stays awake; press Ctrl+C to stop both the link and the app.
# Install the tunnel tool once with:  winget install --id Cloudflare.cloudflared

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$tunnel = Get-Command cloudflared -ErrorAction SilentlyContinue
if (-not $tunnel) {
    $tunnel = Get-ChildItem "$env:ProgramFiles*\cloudflared\cloudflared.exe" -ErrorAction SilentlyContinue | Select-Object -First 1
}
if (-not $tunnel) {
    Write-Host "cloudflared is not installed. Install it once with:" -ForegroundColor Yellow
    Write-Host "    winget install --id Cloudflare.cloudflared"
    Write-Host "then open a new PowerShell window and run this script again."
    exit 1
}
$tunnelExe = if ($tunnel.Source) { $tunnel.Source } else { $tunnel.FullName }

if (-not $env:HF_HOME) { $env:HF_HOME = Join-Path $HOME "hf_cache" }
New-Item -ItemType Directory -Force -Path data | Out-Null

$running = $null
try { $running = Invoke-RestMethod http://127.0.0.1:5000/api/health -TimeoutSec 2 } catch {}
$app = $null
if ($running) {
    Write-Host "The app is already running on port 5000; sharing that one."
} else {
    Write-Host "Starting the app (log: data\app.log, errors: data\app.err.log)..."
    $app = Start-Process python -ArgumentList "app.py" -PassThru -WindowStyle Hidden `
        -RedirectStandardOutput "data\app.log" -RedirectStandardError "data\app.err.log"
}

try {
    Write-Host "Loading the models (1 to 2 minutes)..."
    $health = $null
    while (-not ($health -and $health.ready)) {
        Start-Sleep -Seconds 2
        if ($app -and $app.HasExited) { throw "The app stopped while starting. See data\app.err.log." }
        try { $health = Invoke-RestMethod http://127.0.0.1:5000/api/health -TimeoutSec 3 } catch { $health = $null }
        if ($health -and $health.error) { throw "A model failed to load: $($health.error)" }
    }
    Write-Host ""
    Write-Host "Models ready. Local address: http://127.0.0.1:5000" -ForegroundColor Green
    Write-Host "Starting the public link. Copy the https://....trycloudflare.com address printed below." -ForegroundColor Green
    Write-Host "Keep this window open. Press Ctrl+C to stop." -ForegroundColor Green
    Write-Host ""
    & $tunnelExe tunnel --no-autoupdate --url http://127.0.0.1:5000
}
finally {
    if ($app -and -not $app.HasExited) {
        Stop-Process -Id $app.Id -Force
        Write-Host "App stopped."
    }
}
