$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$n = (Get-ChildItem "$env:LOCALAPPDATA\Microsoft\WinGet\Packages\Ngrok.Ngrok*\ngrok.exe" | Select-Object -First 1).FullName
$env:VISION_REAL_AI = '1'
$env:VISION_DB_PATH = 'artifacts/live/demo.db'
$env:ALLOWED_ORIGINS = 'http://127.0.0.1:5173,http://localhost:5173'
function Wait-Response($url, $expected) {
    for ($i=0; $i -lt 90; $i++) {
        $code = curl.exe -s --max-time 2 -o NUL -w '%{http_code}' $url
        if ($code -eq $expected) { return }
        Start-Sleep 2
    }
    throw "Service check failed: $url"
}
if (!(Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue)) {
    Start-Process -WindowStyle Hidden $python -ArgumentList '-m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000'
}
Wait-Response 'http://127.0.0.1:8000/api/models' '200'
if ('Real AI · PatchCore Cascade' -notin (Invoke-RestMethod http://127.0.0.1:8000/api/models).available) { throw 'GPU API unavailable' }
if (!(Get-NetTCPConnection -LocalPort 8787 -State Listen -ErrorAction SilentlyContinue)) {
    $env:VISION_DEMO_PASSWORD = (Get-Content "$env:LOCALAPPDATA\VisionInspector-demo-password.txt" -Raw).Trim()
    Start-Process -WindowStyle Hidden $python -ArgumentList '-m uvicorn backend.gateway:app --host 127.0.0.1 --port 8787'
    Remove-Item Env:VISION_DEMO_PASSWORD
}
Wait-Response 'http://127.0.0.1:8787/api/models' '401'
if (!(Get-Process ngrok -ErrorAction SilentlyContinue)) {
    Start-Process -WindowStyle Hidden $n -ArgumentList 'http http://127.0.0.1:8787 --url https://purge-kindle-record.ngrok-free.dev --inspect=false'
}
