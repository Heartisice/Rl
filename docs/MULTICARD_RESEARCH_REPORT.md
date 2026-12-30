# Pure-Base GRPO Ablation, Rollout Infra & Two-Stage R1 Study (`Qwen/Qwen2.5-1.5B`)

> **Controlled 4-Experiment RL & Infra Matrix**: Executed across **4 dedicated Google Colab `Tesla T4` GPU sessions** starting from the **unmodified pretrained Base model `Qwen/Qwen2.5-1.5B`** on **2,400 multi-domain training problems** and evaluated on the exact same **240 unseen test problems** (`120 GSM8K` + `60 Countdown` + `60 Multi-Step Algebra`).
> - **SwanLab Unified Study Dashboard**: https://swanlab.cn/@Heartisice/RL-MultiCard-GRPO-Study

## 1. Main Quantitative Ablation & Two-Stage R1 Relay Table (240 Unseen Problems)

| Card / Experiment Variant | Strict `Pass@1` ($\Delta$ vs Base) | Peak `Pass@1` | Lenient `Pass@1` | `GSM8K` | `Countdown` | `Algebra` | `<think>+<answer>` Format |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Step 0: Untrained Pure Base** (`Qwen2.5-1.5B`) | `7.50%` (Baseline) | `7.50%` | `32.50%` | 9.17% | 0.00% | 11.67% | 0.42% |
| **Card 1: Vanilla GRPO (Symmetric Clip [0.80, 1.20] + Length-Mean + Sparse Binary)** | **52.08%** (`+44.58%`) | **`52.08%`** | `53.75%` | 64.17% | 1.67% | 78.33% | 0.00% |
| **Card 2: Dr.GRPO + Fast-Rollout (Unbiased Fixed-Length & No-Std + N-gram Loop Early-Stop)** | **56.25%** (`+48.75%`) | **`56.25%`** | `57.08%` | 64.17% | 1.67% | 95.00% | 0.00% |
| **Card 3: DAPO + Dense Shaping (Clip-Higher [0.80, 1.28] + Countdown Proximity & <think> Bonus)** | **53.33%** (`+45.83%`) | **`56.67%`** | `53.75%` | 63.33% | 0.00% | 86.67% | 98.33% |
| ↳ *exp4_r1_twostage Stage-1 Cold-Start Checkpoint* (80-step CoT DPO-SFT) | `43.33%` (`+35.83%`) | `43.33%` | `43.33%` | 59.17% | 0.00% | 55.00% | 62.50% |
| **Card 4: Two-Stage DeepSeek-R1 Relay (80-Step CoT Cold-Start -> 120-Step Online DAPO + Dense)** | **46.67%** (`+39.17%`) | **`46.67%`** | `46.67%` | 58.33% | 0.00% | 70.00% | 70.00% |

## 2. Rollout Infra Efficiency & Response-Length Bias Analysis

| Card / Variant | Loss Normalization | Loop Early-Stop | Mean Train Response Len | Loop-Pruned Seqs | Rollout `tok/s` | Mean Step Time | Total Wall Time | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `exp1_vanilla_grpo` | `token_mean` | `False` | `147.2 tok` | `0.00%` | `69.3` | `122.1s` | `312.6 min` | `4155 MB` |
| `exp2_drgrpo_fast` | `dr_grpo_fixed` | `True` | `154.7 tok` | `15.00%` | `71.9` | `87.8s` | `232.8 min` | `4155 MB` |
| `exp3_dapo_dense` | `token_mean` | `True` | `138.0 tok` | `12.01%` | `71.3` | `91.6s` | `238.8 min` | `4150 MB` |
| `exp4_r1_twostage` | `token_mean` | `True` | `119.0 tok` | `10.57%` | `64.5` | `86.5s` | `232.0 min` | `4153 MB` |

## 3. Step-by-Step Test `Pass@1` & Format Emergence Progression

- **`exp1_vanilla_grpo`** — [SwanLab Curve](https://swanlab.cn/@Heartisice/RL-MultiCard-GRPO-Study/runs/5l4f6v6i): Step 0: `7.50%` (fmt `0.4%`) $\rightarrow$ Step 35: `51.25%` (fmt `0.0%`) $\rightarrow$ Step 70: `52.08%` (fmt `0.0%`) $\rightarrow$ Step 105: `50.83%` (fmt `0.0%`) $\rightarrow$ Step 140: `52.08%` (fmt `0.0%`)
- **`exp2_drgrpo_fast`** — [SwanLab Curve](https://swanlab.cn/@Heartisice/RL-MultiCard-GRPO-Study/runs/6yfmwq8b): Step 0: `7.50%` (fmt `0.4%`) $\rightarrow$ Step 35: `53.75%` (fmt `0.0%`) $\rightarrow$ Step 70: `54.17%` (fmt `0.0%`) $\rightarrow$ Step 105: `55.42%` (fmt `0.0%`) $\rightarrow$ Step 140: `56.25%` (fmt `0.0%`)
- **`exp3_dapo_dense`** — [SwanLab Curve](https://swanlab.cn/@Heartisice/RL-MultiCard-GRPO-Study/runs/qc1sr33q): Step 0: `7.50%` (fmt `0.4%`) $\rightarrow$ Step 35: `55.83%` (fmt `7.5%`) $\rightarrow$ Step 70: `55.42%` (fmt `97.1%`) $\rightarrow$ Step 105: `56.67%` (fmt `98.8%`) $\rightarrow$ Step 140: `53.33%` (fmt `98.3%`)
- **`exp4_r1_twostage`** — [SwanLab Curve](https://swanlab.cn/@Heartisice/RL-MultiCard-GRPO-Study/runs/6w3fdjpk): Step 0: `43.33%` (fmt `62.5%`) $\rightarrow$ Step 30: `43.75%` (fmt `71.7%`) $\rightarrow$ Step 60: `45.83%` (fmt `72.5%`) $\rightarrow$ Step 90: `45.00%` (fmt `70.0%`) $\rightarrow$ Step 120: `46.67%` (fmt `70.0%`)

## 4. Side-by-Side Qualitative Reasoning Comparison Across All 4 Cards

### Domain: `GSM8K` (`gsm8k_test_149`, Ground Truth = `16`)
- **Question**: Charlie has three times as many Facebook friends as Dorothy. James has four times as many friends on Facebook as Dorothy. If Charlie has 12 friends on Facebook, how many Facebook friends does James have?
- **Untrained Pure Base** [`LENIENT-ONLY`]: `1. Let's denote the number of Facebook friends Dorothy has as \( D \). 2. According to the problem, Charlie has three times as many Facebook friends as Dorothy. Therefore, we can write the equation:    \[    C = 3D    \] 3. We are given that Charlie has 12 friends on Facebook, so`
- **`exp1_vanilla_grpo`** [`PASS`]: `1. Let's denote the number of Facebook friends Dorothy has as D. 2. According to the problem, Charlie has three times as many friends as Dorothy, so Charlie has 3D friends. 3. We are given that Charlie has 12 friends, so we can set up the equation: 3D = 12. 4. Solving for D, we divide both sides of the equation by 3: D`
- **`exp2_drgrpo_fast`** [`PASS`]: `1. Let's denote the number of Facebook friends Dorothy has as D. 2. According to the problem, Charlie has three times as many friends as Dorothy, so Charlie has 3D friends. 3. We are given that Charlie has 12 friends, so we can set up the equation: 3D = 12. 4. Solving for D, we divide both sides of the equation by 3: D`
- **`exp3_dapo_dense`** [`PASS`]: `1. Charlie has 12 friends on Facebook. 2. Charlie has three times as many friends as Dorothy, so Dorothy has 12 / 3 = 4 friends. 3. James has four times as many friends as Dorothy, so James has 4 * 4 = 16 friends. <think> Step 1: ... </think> <answer>16</answer>`
- **`exp4_r1_twostage`** [`FAIL`]: `<think> Charlie has 12/3 = 4 friends on Facebook. Dorothy has 4/4 = 1 friend on Facebook. James has 1*4 = 4 friends on Facebook. </think> <answer>4</answer>`

### Domain: `COUNTDOWN` (`cd_9043_0`, Ground Truth = `((8 + 19) - 4) + 3`)
- **Question**: Using each of the four numbers [8, 4, 19, 3] exactly once with +, -, *, / and parentheses, form an arithmetic expression equal to 26. Output ONLY the arithmetic expression inside <answer>...</answer>.
- **Untrained Pure Base** [`FAIL`]: `8 * 4 + 19 - 3 = 26 <answer>8 * 4 + 19 - 3</answer>`
- **`exp1_vanilla_grpo`** [`FAIL`]: `8 * 4 + 19 - 3 = 26 <answer>8 * 4 + 19 - 3</answer>`
- **`exp2_drgrpo_fast`** [`FAIL`]: `8 * 4 + 19 - 3 = 26 <answer>8 * 4 + 19 - 3</answer>`
- **`exp3_dapo_dense`** [`FAIL`]: `8*4+19-3 <think> Step 1: ... </think> <answer>8*4+19-3</answer>`
- **`exp4_r1_twostage`** [`FAIL`]: `8 * (19 - 3) - 4 = 26 <answer>8 * (19 - 3) - 4</answer>`

### Domain: `ALGEBRA` (`alg_9543_0`, Ground Truth = `1931`)
- **Question**: Evaluate the algebraic expression (28 + 52) * (52 - 28) + 11.
- **Untrained Pure Base** [`FAIL`]: `42`
- **`exp1_vanilla_grpo`** [`PASS`]: `1. First, we need to evaluate the expression inside the parentheses: (28 + 52) * (52 - 28). 2. Calculate the sum inside the first set of parentheses: 28 + 52 = 80. 3. Calculate the difference inside the second set of parentheses: 52 - 28 = 24. 4. Now, we can multiply the results from steps 2 and 3: 80 * 24 = 1920. 5. F`
- **`exp2_drgrpo_fast`** [`PASS`]: `1. First, we need to evaluate the expression inside the parentheses: (28 + 52) * (52 - 28). 2. Calculate the sum inside the first set of parentheses: 28 + 52 = 80. 3. Calculate the difference inside the second set of parentheses: 52 - 28 = 24. 4. Now, we can multiply the results from steps 2 and 3: 80 * 24 = 1920. 5. F`
- **`exp3_dapo_dense`** [`PASS`]: `1. Evaluate the expression inside the parentheses: (28 + 52) = 80 2. Evaluate the expression inside the other parentheses: (52 - 28) = 24 3. Multiply the results from steps 1 and 2: 80 * 24 = 1920 4. Add 11 to the result from step 3: 1920 + 11 = 1931 <think> Step 1: ... </think> <answer>1931</answer>`
- **`exp4_r1_twostage`** [`PASS`]: `<think> Step 1: First, we need to solve the expression inside the parentheses. Step 2: 28 + 52 = 80 Step 3: 52 - 28 = 24 Step 4: Now we have (80) * (24) + 11 Step 5: 80 * 24 = 1920 Step 6: 1920 + 11 = 1931 </think> <answer>1931</answer>`

