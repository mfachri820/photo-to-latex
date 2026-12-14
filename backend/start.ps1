# Starts the Photo -> LaTeX model server and (if cloudflared is installed) a free HTTPS tunnel to it.
# The Google Docs sidebar runs on https://*.googleusercontent.com, and Chrome blocks such pages from
# calling http://localhost, so the tunnel URL is what you paste into the sidebar's Settings.
#
#   powershell -ExecutionPolicy Bypass -File backend\start.ps1
#
$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$py = Join-Path $here '.venv\Scripts\python.exe'
if (-not (Test-Path $py)) { throw "No venv found at $py. See README.md -> Setup." }

$port = if ($env:PORT) { $env:PORT } else { '8000' }

# A server left over from an earlier run (e.g. a closed terminal) still holds the port; stop it.
Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue |
  Select-Object -ExpandProperty OwningProcess -Unique | ForEach-Object {
    $old = Get-Process -Id $_ -ErrorAction SilentlyContinue
    if ($old) {
      Write-Host "Port $port is taken by an old $($old.ProcessName) (PID $($old.Id)); stopping it." -ForegroundColor Yellow
      Stop-Process -Id $old.Id -Force
    }
  }
Start-Sleep -Milliseconds 500
$server = Start-Process -FilePath $py -ArgumentList "`"$(Join-Path $here 'server.py')`"" `
          -WorkingDirectory $here -NoNewWindow -PassThru

try {
  $cf = Join-Path $here 'bin\cloudflared.exe'
  if (-not (Test-Path $cf)) { $cf = (Get-Command cloudflared -ErrorAction SilentlyContinue).Source }
  if (-not $cf) {  # winget installs here; PATH only updates in new terminals
    $cf = @("${env:ProgramFiles(x86)}\cloudflared\cloudflared.exe", "$env:ProgramFiles\cloudflared\cloudflared.exe") |
          Where-Object { Test-Path $_ } | Select-Object -First 1
  }
  if ($cf) {
    Start-Sleep -Seconds 2
    Write-Host ''
    Write-Host 'Opening an HTTPS tunnel. Copy the https://....trycloudflare.com URL below into' -ForegroundColor Cyan
    Write-Host 'the sidebar: Settings -> Model server URL (the URL changes every time you restart).' -ForegroundColor Cyan
    Write-Host "API key: $((Get-Content (Join-Path $here '.api_key') -ErrorAction SilentlyContinue))" -ForegroundColor Cyan
    Write-Host ''
    & $cf tunnel --no-autoupdate --url "http://localhost:$port"
  } else {
    Write-Host ''
    Write-Host 'cloudflared not found, so the server is only reachable at http://localhost:' $port -ForegroundColor Yellow
    Write-Host 'Chrome usually blocks Docs from reaching localhost. Install cloudflared for the tunnel:' -ForegroundColor Yellow
    Write-Host '   winget install --id Cloudflare.cloudflared' -ForegroundColor Yellow
    Write-Host 'Press Ctrl+C to stop.'
    Wait-Process -Id $server.Id
  }
} finally {
  if (-not $server.HasExited) { Stop-Process -Id $server.Id -Force }
}
