# Pure Base Model Post-Training Benchmark Report (`Qwen/Qwen2.5-1.5B` on `Tesla T4`)

> **Before vs. After Experimental Design (DeepSeek-R1-Zero Paradigm)**: Executed on **`Tesla T4`** starting from the **unmodified pretrained Base model `Qwen/Qwen2.5-1.5B`** (zero prior SFT/RLHF), comparing **Untrained Base (Step 0)** against **DPO+RPO**, **Curriculum PPO**, and **GRPO/DAPO** on the exact same **240 unseen test problems** (`120 GSM8K` + `60 Countdown` + `60 Multi-Step Algebra`).

## 1. Before-vs-After Held-Out Test Benchmark (`Pass@1` on 240 Unseen Problems)

| Stage / Method | Strict `<answer>` `Pass@1` ($\Delta$ vs Base) | Lenient `Pass@1` | `GSM8K` | `Countdown` | `Algebra` | `<think>+<answer>` Format |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Before Training: Base Zero-Shot** (`Qwen2.5-1.5B`) | `7.50%` (Baseline) | `32.50%` | 9.17% | 0.00% | 11.67% | 0.42% |
| **After DPO + RPO-SFT** (Offline Pairs) | **50.42%** (`+42.92%`, Peak `51.25%`) | `50.42%` | 65.00% | 0.00% | 71.67% | 79.17% |
| **After Curriculum PPO** (MLP Critic + Warmup + GAE) | **46.25%** (`+38.75%`, Peak `47.08%`) | `46.67%` | 54.17% | 1.67% | 75.00% | 2.92% |
| **After GRPO / DAPO** (Group Rollout + Clip-Higher) | **57.08%** (`+49.58%`, Peak `57.08%`) | `57.50%` | 70.83% | 1.67% | 85.00% | 0.83% |

## 2. Step-by-Step Test `Pass@1` Progression (From Step 0 Base to Final)

- **DPO**: Step 0: `7.50%` $\rightarrow$ Step 80: `32.50%` $\rightarrow$ Step 160: `48.33%` $\rightarrow$ Step 240: `51.25%` $\rightarrow$ Step 320: `50.42%`
- **PPO**: Step 0: `7.50%` $\rightarrow$ Step 40: `44.17%` $\rightarrow$ Step 80: `47.08%` $\rightarrow$ Step 120: `45.42%` $\rightarrow$ Step 160: `46.25%`
- **GRPO**: Step 0: `7.50%` $\rightarrow$ Step 45: `53.33%` $\rightarrow$ Step 90: `55.00%` $\rightarrow$ Step 135: `56.25%` $\rightarrow$ Step 180: `57.08%`

## 3. SwanLab Telemetry & Hardware Utilization

- **SwanLab Project Overview**: https://swanlab.cn/@Heartisice/RL-Industrial-Base-3B
- **DPO** (`dpo-rpo-t4-qwen2.5-1.5b-base`): `320` steps | Peak PyTorch VRAM = `4363 MB` | SwanLab: https://swanlab.cn/@Heartisice/RL-Industrial-Base-3B/runs/zxkkbzzs
- **PPO** (`ppo-curriculum-t4-qwen2.5-1.5b-base`): `160` steps | Peak PyTorch VRAM = `3981 MB` | SwanLab: https://swanlab.cn/@Heartisice/RL-Industrial-Base-3B/runs/ov0232c0
- **GRPO** (`grpo-dapo-t4-qwen2.5-1.5b-base`): `180` steps | Peak PyTorch VRAM = `4155 MB` | SwanLab: https://swanlab.cn/@Heartisice/RL-Industrial-Base-3B/runs/huwvjf90

## 4. Qualitative Before-vs-After Reasoning Showcase (Same Unseen Test Problems)

### Domain: `GSM8K` (`gsm8k_test_149`, Ground Truth = `16`)
- **Question**: Charlie has three times as many Facebook friends as Dorothy. James has four times as many friends on Facebook as Dorothy. If Charlie has 12 friends on Facebook, how many Facebook friends does James have?
- **Before Training (Pure Base)** [`LENIENT-ONLY`]: `1. Let's denote the number of Facebook friends Dorothy has as \( D \). 2. According to the problem, Charlie has three times as many Facebook friends as Dorothy. Therefore, we can write the equation:    \[    C = 3D    \] 3. We are given that Charlie has 12 friends on Facebook, so:    \[    C = 12    \] 4. Substituting `
- **After DPO** [`PASS`]: `<think> Let's break down the problem step by step:  1. Charlie has 12 Facebook friends. 2. Charlie has three times as many friends as Dorothy, so Dorothy has 12 / 3 = 4 Facebook friends. 3. James has four times as many friends as Dorothy, so James has 4 * 4 = 16 Facebook friends. </think> <answer>16</answer>`
- **After PPO** [`PASS`]: `1. Let's denote the number of Facebook friends Dorothy has as D. 2. According to the problem, Charlie has three times as many friends as Dorothy, so Charlie has 3D friends. 3. We are given that Charlie has 12 friends, so we can set up the equation 3D = 12. 4. Solving for D, we find that D = 12 / 3 = 4. 5. Now, let's de`
- **After GRPO** [`PASS`]: `1. Charlie has 12 friends on Facebook. 2. Charlie has three times as many friends as Dorothy, so Dorothy has 12 / 3 = 4 friends. 3. James has four times as many friends as Dorothy, so James has 4 * 4 = 16 friends. <answer>16</answer>`

### Domain: `COUNTDOWN` (`cd_9043_0`, Ground Truth = `((8 + 19) - 4) + 3`)
- **Question**: Using each of the four numbers [8, 4, 19, 3] exactly once with +, -, *, / and parentheses, form an arithmetic expression equal to 26. Output ONLY the arithmetic expression inside <answer>...</answer>.
- **Before Training (Pure Base)** [`FAIL`]: `8 * 4 + 19 - 3 = 26 <answer>8 * 4 + 19 - 3</answer>`
- **After DPO** [`FAIL`]: `<think> Step 1: We need to get close to 26 using the numbers 8, 4, 19, and 3. Step 2: We can start by multiplying 19 and 3 to get 57. Step 3: Then, we can subtract 4 from 57 to get 53. Step 4: Finally, we can add 8 to 53 to get 61. Step 5: However, we need to get closer to 26. Step 6: We can subtract 3 from 61 to get 5`
- **After PPO** [`FAIL`]: `19 - 3 * 4 + 8 = 26 <answer>19 - 3 * 4 + 8 = 26</answer>`
- **After GRPO** [`FAIL`]: `8 * 4 + 19 - 3 <answer>8 * 4 + 19 - 3</answer>`

### Domain: `ALGEBRA` (`alg_9543_0`, Ground Truth = `1931`)
- **Question**: Evaluate the algebraic expression (28 + 52) * (52 - 28) + 11.
- **Before Training (Pure Base)** [`FAIL`]: `42`
- **After DPO** [`PASS`]: `<think> Step 1: First, we need to evaluate the expression inside the parentheses. Step 2: 28 + 52 = 80 Step 3: 52 - 28 = 24 Step 4: Now, we multiply the results from Step 2 and Step 3. Step 5: 80 * 24 = 1920 Step 6: Finally, we add 11 to the result from Step 5. Step 7: 1920 + 11 = 1931 </think> <answer>1931</answer>`
- **After PPO** [`PASS`]: `28 + 52 = 80 52 - 28 = 24 80 * 24 = 1920 1920 + 11 = 1931 <answer>1931</answer>`
- **After GRPO** [`PASS`]: `1. First, we need to evaluate the expression inside the parentheses: (28 + 52) = 80 and (52 - 28) = 24. 2. Next, we multiply the results: 80 * 24 = 1920. 3. Finally, we add 11 to the product: 1920 + 11 = 1931. <answer>1931</answer>`
