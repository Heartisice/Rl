# 上海出差 4 天全自动云端 RL × LLM Infra 科研实验日志 (`SHANGHAI_TRIP_DAILY_LOG`)

- **最新自动更新时间**: `2027-01-03 02:03:16 UTC+8`
- **实验队列进度**: **`0 / 8`** 个主干云端 GPU 实验已完成（外加第 1、2 轮已完成的 7 个工业级基准实验，累计 **`7`** 个完整 GPU 实验）
- **算力巡检状态**: Initial Pre-Flight Verified: Balance = 2452.99 CU, Active Sessions = 0
- **SwanLab 专属实时手机/网页看板**: https://swanlab.cn/@Heartisice/RL-4Day-Shanghai-Research
- **历史对照看板**:
  - 第 1 轮（Pure Base `DPO vs PPO vs GRPO`）: https://swanlab.cn/@Heartisice/RL-Industrial-Base-3B
  - 第 2 轮（4 路 `GRPO / Dr.GRPO / DAPO / 2-Stage R1` 消融）: https://swanlab.cn/@Heartisice/RL-MultiCard-GRPO-Study

---

## 1. 四天实验队列总览与实时状态

| 次序 | 实验 ID | 研究课题与核心机制 | 状态 | 抢占显卡 | 模型基座 | 耗时 (min) |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| 1 | `exp5_antihack_drgrpo` | Wave 1A: Anti-Hacking Genuine CoT + Dr.GRPO + Clip-Higher + G=8 (1.5B Base) | 待执行 / 运行中 | 自动抢 `H100->A100->L4->T4` | 见配置 | - |
| 2 | `exp6_lossless_r1_dual` | Wave 1B: Lossless Dual-Adapter Two-Stage R1 (0% BF16 Merge Loss, 1.5B Base) | 待执行 / 运行中 | 自动抢 `H100->A100->L4->T4` | 见配置 | - |
| 3 | `exp7_entropy_tree_grpo` | Wave 1C: High-Entropy KV-Forking Tree Rollout RLVR (G=8, 1.5B Base) | 待执行 / 运行中 | 自动抢 `H100->A100->L4->T4` | 见配置 | - |
| 4 | `exp8_scale_0p5b_base` | Wave 2A: Pure-Base Scaling Law Anchor (Qwen2.5-0.5B Pure Base) | 待执行 / 运行中 | 自动抢 `H100->A100->L4->T4` | 见配置 | - |
| 5 | `exp9_scale_3b_base` | Wave 2B: Pure-Base Scaling Law Upper Tier (Qwen2.5-3B Pure Base) | 待执行 / 运行中 | 自动抢 `H100->A100->L4->T4` | 见配置 | - |
| 6 | `exp10_infra_systems_bench` | Wave 3A: RL x LLM Infra End-to-End Systems & Triton Kernel Benchmark | 待执行 / 运行中 | 自动抢 `H100->A100->L4->T4` | 见配置 | - |
| 7 | `exp11_flagship_champion` | Wave 3B: Flagship Champion (Qwen2.5-7B Base or Qwen2.5-3B Lossless 2-Stage R1) | 待执行 / 运行中 | 自动抢 `H100->A100->L4->T4` | 见配置 | - |
| 8 | `exp12_long_horizon_300` | Wave 4: Extended 300-Step Long-Horizon Online RLVR Convergence Study | 待执行 / 运行中 | 自动抢 `H100->A100->L4->T4` | 见配置 | - |
