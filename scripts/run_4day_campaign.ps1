$ErrorActionPreference = "Continue"
$repo = "e:\InfraProject\RL"
$py = "E:\anaconda3\envs\cook-rag\python.exe"
$colabLive = "$env:USERPROFILE\.local\bin\colab-live.ps1"
$colabCheck = "C:\Users\15829\.local\bin\colab-check.cmd"

Set-Location -LiteralPath $repo

$queue = @(
    @{ Id = "exp5_antihack_drgrpo";      Cfg = "configs/w1_exp5_antihack_drgrpo.yaml" },
    @{ Id = "exp6_lossless_r1_dual";     Cfg = "configs/w1_exp6_lossless_r1_dual.yaml" },
    @{ Id = "exp7_entropy_tree_grpo";    Cfg = "configs/w1_exp7_entropy_tree_grpo.yaml" },
    @{ Id = "exp8_scale_0p5b_base";      Cfg = "configs/w2_exp8_scale_0p5b_base.yaml" },
    @{ Id = "exp9_scale_3b_base";        Cfg = "configs/w2_exp9_scale_3b_base.yaml" },
    @{ Id = "exp10_infra_systems_bench"; Cfg = "configs/w3_exp10_infra_bench.yaml" },
    @{ Id = "exp11_flagship_champion";   Cfg = "configs/w3_exp11_flagship_champion.yaml" },
    @{ Id = "exp12_long_horizon_300";    Cfg = "configs/w4_exp12_long_horizon_300.yaml" }
)

function Test-ExpCompleted([string]$expId) {
    $dirs = Get-ChildItem -LiteralPath $repo -Directory -Filter "results-live-*" -ErrorAction SilentlyContinue
    foreach ($d in $dirs) {
        $sf = Join-Path $d.FullName "exp_summary.json"
        if (Test-Path -LiteralPath $sf) {
            $raw = Get-Content -LiteralPath $sf -Raw -Encoding UTF8 | ConvertFrom-Json
            if ($raw.exp_id -eq $expId) {
                return $true
            }
        }
    }
    return $false
}

function Clear-EmptyResultDirs {
    Get-ChildItem -LiteralPath $repo -Directory -Filter "results-live-*" -ErrorAction SilentlyContinue | ForEach-Object {
        if ((Get-ChildItem -LiteralPath $_.FullName -Force | Measure-Object).Count -eq 0) {
            Remove-Item -LiteralPath $_.FullName -Force -ErrorAction SilentlyContinue
        }
    }
}

Write-Host "=== [Shanghai 4-Day Autonomous GPU Research Campaign Started: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] ==="

foreach ($item in $queue) {
    $eid = $item.Id
    $cfgPath = $item.Cfg

    if (Test-ExpCompleted $eid) {
        Write-Host "[Skip] $eid already has completed exp_summary.json."
        continue
    }

    for ($attempt = 1; $attempt -le 3; $attempt++) {
        Clear-EmptyResultDirs
        Write-Host "`n>>> [Launching $eid | Attempt $attempt/3 | Config: $cfgPath | $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] <<<"

        & $colabLive gpu-job colab_4day_job.py `
          --requirements requirements.txt `
          --upload src/__init__.py content/src_init.py `
          --upload src/fused_ops.py content/src_fused_ops.py `
          --upload src/common.py content/src_common.py `
          --upload src/infra_rollout.py content/src_infra_rollout.py `
          --upload src/datasets_industrial.py content/src_datasets_industrial.py `
          --upload src/evaluator.py content/src_evaluator.py `
          --upload src/tracker.py content/src_tracker.py `
          --upload src/dpo.py content/src_dpo.py `
          --upload src/ppo.py content/src_ppo.py `
          --upload src/grpo.py content/src_grpo.py `
          --upload src/benchmark_infra.py content/src_benchmark_infra.py `
          --upload src/run_campaign.py content/src_run_campaign.py `
          --upload $cfgPath content/cfg_exp.yaml `
          --download content/results/exp_summary.json `
          --download content/results/checkpoints_and_swanlog.zip

        $jobRc = $LASTEXITCODE
        $checkOut = (& $colabCheck 2>&1 | Out-String)
        Write-Host $checkOut

        $balMatch = [regex]::Match($checkOut, "Current balance:\s*([0-9.]+)\s*compute units")
        $sessMatch = [regex]::Match($checkOut, "Active sessions:\s*([0-9]+)")
        $balNote = if ($balMatch.Success) {
            "Remaining Balance = ``$($balMatch.Groups[1].Value) CU``, Active Sessions = ``$($sessMatch.Groups[1].Value)``"
        } else {
            "Verified via colab-check.cmd"
        }

        if ($jobRc -eq 0 -and (Test-ExpCompleted $eid)) {
            Write-Host "[Completed] $eid finished cleanly! Syncing SwanLab, updating plots/daily log, and pushing to GitHub..."
            & $py scripts/sync_and_log_experiment.py $balNote

            git add docs/ configs/ src/ scripts/ colab_4day_job.py
            if (Test-Path -LiteralPath "paper") { git add paper/ }
            $diffStat = (git status --porcelain)
            if ($diffStat) {
                git commit -m "exp(4day): complete $eid, sync SwanLab & update daily research log/figures"
                for ($pTry = 1; $pTry -le 4; $pTry++) {
                    git push origin main
                    if ($LASTEXITCODE -eq 0) { break }
                    Start-Sleep -Seconds (15 * $pTry)
                }
            }
            break
        }

        Write-Host "[Retry Notice] $eid exited with code $jobRc on attempt $attempt/3. Waiting 75s before retry..."
        Start-Sleep -Seconds 75
    }
}

Write-Host "=== [All 8 Primary 4-Day GPU Campaign Waves Processed at $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] ==="
