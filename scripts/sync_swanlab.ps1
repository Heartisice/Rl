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

if (-not (Test-Path -LiteralPath (Join-Path $HOME ".swanlab"))) {
    Write-Host "首次在本机同步 SwanLab，请按提示完成一次本机登录 (swanlab login)：" -ForegroundColor Cyan
    & $swanlabExe login
}

$runDirs = @(Get-ChildItem -LiteralPath $SwanlogDir -Directory -Filter "run-*" | Sort-Object Name | ForEach-Object { $_.FullName })
if ($runDirs.Count -eq 0) {
    throw "在 $SwanlogDir 下未找到任何 run-* 实验日志目录。"
}

Write-Host "正在将 $($runDirs.Count) 组实验曲线 (DPO / PPO / GRPO) 同步至 SwanLab 项目 [$Project]..." -ForegroundColor Green
& $swanlabExe sync -p $Project @runDirs
Write-Host "SwanLab 云端同步完成！" -ForegroundColor Green
