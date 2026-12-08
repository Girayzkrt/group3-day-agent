# Start our day agent on the shared SURF bus with B's bridge (part_b). Windows.
# Needs: the tenant stack (cltl-apps-tenant) running with the same tenant id, and llama-server on port 8080.
#
# Usage (from the repo root):
#   powershell -ExecutionPolicy Bypass -File scripts\start_bridge.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\start_bridge.ps1 -Tenant group3giray -NoQwen   # own tenant, no photo descriptions
#   powershell -ExecutionPolicy Bypass -File scripts\start_bridge.ps1 -Config C:\path\custom_server.config -Voice
#
# Results go to runs\<scenario id>\ in this repo (git-ignored).
# The course custom_server.config is git-ignored too: keep it in config\ or pass -Config.
param(
    [string]$Config = (Join-Path $PSScriptRoot '..\config\custom_server.config'),
    [string]$Tenant = 'group3',
    [switch]$Voice,
    [switch]$NoQwen
)
$Repo = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
if (-not (Test-Path -LiteralPath $Config)) {
    Write-Error "Course config not found: $Config (copy custom_server.config into config\ or pass -Config)"; exit 1
}
$text = Get-Content -LiteralPath $Config -Encoding UTF8
$env:CLTL_AMQP_URL = (($text | Select-String '^server:\s*(\S+)')[0].Matches[0].Groups[1].Value)
$env:CLTL_STORAGE_URL = (($text | Select-String '^storage_url:\s*(\S+)')[0].Matches[0].Groups[1].Value)
$env:CLTL_TENANT = $Tenant
$env:CLTL_CHATUI_URL = 'http://localhost:8003/chatui'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONPATH = "$Repo\src"

# Qwen photo descriptions are optional. Without them the agent asks about the photo instead.
if (-not $NoQwen -and -not $env:DASHSCOPE_API_KEY) {
    $key = Read-Host 'Qwen key from Steven (Enter to skip)' -AsSecureString
    $plain = [Runtime.InteropServices.Marshal]::PtrToStringAuto([Runtime.InteropServices.Marshal]::SecureStringToBSTR($key))
    if ($plain) {
        $env:DASHSCOPE_API_KEY = $plain
        if (-not $env:QWEN_BASE_URL) { $env:QWEN_BASE_URL = Read-Host 'Qwen base URL from Steven' }
    }
}

$extra = @(); if ($Voice) { $extra += '--windows-voice' }
Write-Host "Tenant: $Tenant   Results: $Repo\runs"
Push-Location $Repo
try {
    & "$Repo\.venv\Scripts\python.exe" -u -m part_b robot --agent cltl.day_agent.robot_agent:RobotDayAgent --mode live --runs "$Repo\runs" @extra
} finally { Pop-Location }
