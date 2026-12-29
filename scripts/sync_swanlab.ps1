param(
    [string]$Project = "RL-Industrial-Base-3B",
    [string]$SwanlogDir = ""
)

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
if (-not $SwanlogDir) {
    $SwanlogDir = Join-Path $repoRoot "outputs\industrial_a100\swanlog"
}

$swanlabExe = $env:SWANLAB_EXE
if (-not $swanlabExe) {
    $cmd = Get-Command swanlab -ErrorAction SilentlyContinue
    if ($cmd) {
        $swanlabExe = $cmd.Source
    } else {
        $condaCmd = Get-Command conda -ErrorAction SilentlyContinue
        if ($condaCmd) {
            $condaBase = Split-Path -Parent (Split-Path -Parent $condaCmd.Source)
            $candidates = Get-ChildItem -Path (Join-Path $condaBase "envs\*\Scripts\swanlab.exe"), (Join-Path $condaBase "Scripts\swanlab.exe") -ErrorAction SilentlyContinue
            if ($candidates) {
                $swanlabExe = $candidates[0].FullName
            }
        }
    }
}

if (-not $swanlabExe) {
    throw "未找到 swanlab 可执行文件，请先安装 (pip install swanlab) 或设置环境变量 `$env:SWANLAB_EXE。"
}

$Host.UI.RawUI.WindowTitle = "SwanLab 云端同步 | $Project"
# 直连国内 SwanLab API，避免经过海外系统代理触发 HTTP 522 超时
$env:NO_PROXY = "swanlab.cn,api.swanlab.cn,.swanlab.cn,localhost,127.0.0.1"
$env:no_proxy = $env:NO_PROXY

& $swanlabExe verify
if ($LASTEXITCODE -ne 0) {
    Write-Host ""
    Write-Host "首次在本机上传 SwanLab，请粘贴一次你的 SwanLab API Key 并按回车（输入时不会回显明文）：" -ForegroundColor Cyan
    & $swanlabExe login
    if ($LASTEXITCODE -ne 0) {
        Write-Host "登录未完成，按回车退出..." -ForegroundColor Red
        [void](Read-Host)
        exit 1
    }
}

$runDirs = @(Get-ChildItem -LiteralPath $SwanlogDir -Directory -Filter "run-*" | Sort-Object Name | ForEach-Object { $_.FullName })
if ($runDirs.Count -eq 0) {
    throw "在 $SwanlogDir 下未找到任何 run-* 实验日志目录。"
}

$syncLog = Join-Path (Split-Path -Parent $SwanlogDir) "swanlab_sync.log"
Write-Host ""
Write-Host "正在将 $($runDirs.Count) 组实验曲线 (DPO / PPO / GRPO) 同步至 SwanLab 项目 [$Project]..." -ForegroundColor Green
& $swanlabExe sync -p $Project @runDirs 2>&1 | Tee-Object -FilePath $syncLog
$rc = $LASTEXITCODE
if ($rc -ne 0) {
    Write-Host "同步过程中出现异常 (exit=$rc)，按回车关闭窗口..." -ForegroundColor Red
    [void](Read-Host)
    exit $rc
}
Write-Host ""
Write-Host "SwanLab 云端同步全部完成！3 秒后自动关闭窗口..." -ForegroundColor Green
Start-Sleep -Seconds 3
