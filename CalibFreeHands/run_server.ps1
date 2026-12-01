# The processing server (the GPU computer). Prints its addresses and the access token for the client.
#   .\run_server.ps1                      random token, port 8765
#   .\run_server.ps1 -Token demo -Port 9000
param([int]$Port = 8765, [string]$Token = "", [switch]$NoToken)
$env:PYTHONPATH = Join-Path $PSScriptRoot "src"
$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) { $python = "python" }
$arguments = @("-m", "calibfreehands.server", "--port", $Port)
if ($NoToken) { $arguments += "--no-token" } elseif ($Token) { $arguments += @("--token", $Token) }
& $python @arguments
