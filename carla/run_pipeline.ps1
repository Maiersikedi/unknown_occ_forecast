# CARLA -> UOF 一键流程（Windows PowerShell）
# 用法（在 Windows Terminal / PowerShell 里）:
#   powershell -ExecutionPolicy Bypass -File C:\carla\scripts\run_pipeline.ps1
#   powershell -ExecutionPolicy Bypass -File C:\carla\scripts\run_pipeline.ps1 -Frames 60 -SeqOut C:\carla\seq2 -UofOut C:\carla\uof2
param(
  [int]$Frames = 40,
  [double]$Dt = 0.1,
  [string]$SeqOut = "C:\carla\seq_run",
  [string]$UofOut = "C:\carla\uof_run",
  [int]$T0 = 5
)
$ErrorActionPreference = "Continue"
$py = "C:\Users\Mkd\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe"

Write-Host "== 1) stop old CARLA =="
Get-Process CarlaUE4* -ErrorAction SilentlyContinue | Stop-Process -Force
Start-Sleep -Seconds 2

Write-Host "== 2) start server (wait for port 2000) =="
$p = Start-Process -FilePath "C:\carla\CarlaUE4.exe" -ArgumentList "-quality-level=Low","-RenderOffScreen","-ResX=800","-ResY=600" -WorkingDirectory "C:\carla" -PassThru
$ok = $false
for ($i = 0; $i -lt 60; $i++) {
  Start-Sleep -Seconds 3
  try {
    $c = New-Object System.Net.Sockets.TcpClient
    $c.Connect("127.0.0.1", 2000); $c.Close(); $ok = $true; break
  } catch {}
}
if (-not $ok) { Write-Host "FAIL: server not listening on 2000 after 180s"; exit 1 }
Start-Sleep -Seconds 25

Write-Host "== 3) check carla python package (reinstall wheel if missing) =="
$o = & $py -c "import carla" 2>&1
if ($LASTEXITCODE -ne 0) {
  Write-Host "carla package missing -> installing wheel"
  & $py -m pip install --no-deps "C:\carla\PythonAPI\carla\dist\carla-0.9.16-cp312-cp312-win_amd64.whl" | Select-Object -Last 1
}

Write-Host "== 4) verify (sync rgb+depth) =="
& $py "C:\carla\scripts\carla_verify.py" --out "C:\carla\verify_sync.npz"

Write-Host "== 5) capture $Frames frames =="
& $py "C:\carla\scripts\carla_capture_seq.py" --frames $Frames --dt $Dt --out $SeqOut

Write-Host "== 6) convert -> UOF npz =="
& $py "C:\carla\scripts\carla_seq_to_uof.py" --seq $SeqOut --out $UofOut --t0 $T0

Write-Host "== 7) stop server =="
Get-Process CarlaUE4* -ErrorAction SilentlyContinue | Stop-Process -Force
Write-Host "DONE -> $UofOut"
