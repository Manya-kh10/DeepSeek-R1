# Reproducing DeepSeek-R1-Zero on a Free GPU: GRPO on the Countdown Puzzle

I trained **Qwen2.5-1.5B-Instruct** with **GRPO** (the reinforcement learning algorithm behind DeepSeek-R1) to solve the Countdown arithmetic puzzle, using only free Kaggle and Colab T4 GPUs. I also implemented the GRPO update from scratch and ran controlled ablations to find out what actually drives learning.

**Main finding:** a small "format" reward, meant to keep answers well structured, **made the model think less**. Removing it raised test accuracy from **9.5% to 15.5–25.5%** across two training seeds (pooled p = 0.0005), and the model began visibly searching for solutions.

**Trained adapter:** https://huggingface.co/ManyaKh-10/qwen2.5-1.5b-countdown-grpo-lora

---

## Results at a glance

200 held-out test problems, greedy decoding, Qwen2.5-1.5B-Instruct + LoRA, 150 GRPO steps per run.

| Run | What changed | Accuracy | 95% range | Avg tokens | Self-check ("aha") rate |
|---|---|---|---|---|---|
| Untrained | — | 4.5% (9/200) | 2.4–8.3% | 160 | 0% |
| Day 2 | GRPO, format weight 0.2, 8 tries | 9.5% (19/200) | 6.2–14.4% | 65 | 0% |
| **Ablation A, seed 42** | **format weight 0** | **25.5% (51/200)** | **20.0–32.0%** | **250** | **4%** |
| **Ablation A, seed 7** | same as above, new seed | **15.5% (31/200)** | **11.1–21.2%** | **288** | **6.5%** |
| Ablation B | format weight 0, 16 tries | 14.5% (29/200) | 10.3–20.0% | 188 | 5% |

Significance (Fisher's exact test on the counts):

| Comparison | p-value | Verdict |
|---|---|---|
| Untrained → Day 2 | 0.076 | Suggestive, not conclusive |
| Day 2 → Ablation A (both seeds pooled, 82/400) | 0.0005 | Real improvement |
| Day 2 → Ablation A, seed 42 | < 0.0001 | Real improvement |
| Day 2 → Ablation A, seed 7 | 0.096 | Same direction, not significant alone |
| Ablation A seed 42 → seed 7 | 0.018 | **Large run-to-run variation** |
| Ablation A seed 7 → Ablation B | 0.89 | No real difference |

---

## Background: why this project

Until 2025, making a model reason well usually meant fine-tuning it on step-by-step solutions written by people. **DeepSeek-R1-Zero** (January 2025) showed another way. Give the model problems whose answers can be **checked by code**, let it try many times, and reward only the correct final answers. The model learned on its own to think longer, try alternatives and check its work. This recipe, *reinforcement learning with verifiable rewards*, is now standard for reasoning, coding and agent models.

The algorithm behind it, **GRPO** (Group Relative Policy Optimization), samples a *group* of answers for each prompt and reinforces the answers that score above the group's average. It needs no separate critic network, which is what makes RL training feasible on a single free GPU.

This project reproduces that idea at small scale, following TinyZero and Mini-R1, and asks what actually makes it work.

---

## Method

### Task: Countdown
Given numbers and a target, for example `[3, 5, 7] → 22`, write an equation using + − × ÷ that uses each number exactly once: `3*5+7`. It takes several reasoning steps, but code can verify any answer instantly.

- **Generator:** builds a random equation first and uses its result as the target, so every problem is solvable. Uses 3 numbers from 1 to 20, targets 1 to 100.
- **Data:** 2,000 training problems and 200 test problems, generated from fixed seeds. Any test problem that also appears in training is removed.

### Rewards
| Reward | Returns 1.0 when |
|---|---|
| `format_reward` | Output is exactly `<think>…</think><answer>…</answer>`, each tag once |
| `correctness_reward` | The last `<answer>` uses each given number exactly once and equals the target |

Model output is parsed with Python's `ast` module, never `eval()`, so only integers and + − × ÷ are allowed. The reward functions have **23 unit tests** (`src/test_rewards.py`), which caught a real loophole: two `<answer>` blocks let a model hedge between two guesses.

### Training setup
| Setting | Value |
|---|---|
| Model | Qwen2.5-1.5B-Instruct, base weights in fp16 (frozen) |
| Fine-tuning | LoRA, r=16, α=32, all linear layers (~18M trainable weights, ~1.2%) |
| Algorithm | GRPO via Hugging Face TRL 1.19 (`loss_type="dapo"`, β=0, ε=0.2) |
| Group size | 8 tries per problem (16 in Ablation B) |
| Batch | 32 answers per step (4 problems × 8 tries) |
| Steps | 150, learning rate 1e-5, 10 warmup steps |
| Max length | 512 tokens |
| Hardware | One NVIDIA T4 (15 GB), Kaggle free tier, about 75 min per run |

---

## Findings

### 1. Model size decides whether RL can start
Before training, I sampled 8 answers for each of 50 problems and counted **mixed groups** (some answers right, some wrong), the only groups GRPO can learn from. Qwen 0.5B had **3 of 50**; Qwen 1.5B had **15 of 50**. RL amplifies successes the model already produces, so I trained 1.5B.

### 2. The format reward took over
With format weight 0.2, format went from 36% to **100%**, but answers shrank from 160 to **65 tokens**. The model learned a template "thinking" sentence followed by a guess, e.g. `(20 - 7) * 2 = 29` (actually 26).

**Why a weight of 0.2 still dominated:** GRPO divides each group's rewards by their standard deviation. In a group where every answer was wrong, the only difference was format (0.2 vs 0), yet the normalised advantages came out as **±0.93**: a full-strength push. The reward weight was effectively erased.

### 3. The learning signal ran out
Groups where every answer scored the same (no learning signal) rose from **2.5% to 65%** once every answer had perfect tags. Two-thirds of late training taught nothing, and accuracy plateaued at 9.5%.

### 4. Removing the format reward made the model search
With format weight 0 (**Ablation A**), accuracy rose to **25.5%** (seed 42) and **15.5%** (seed 7), both above Day 2's 9.5%. On both seeds answers grew longer (250 and 288 tokens) and showed real search behaviour:

```
[3, 7, 16] -> 55
First, let's consider multiplication as it could potentially give us a large enough product:
<answer>3 * 16 = 48</answer>
Now we have 48 left to reach 55. We can add 7 to get close to our target:
<answer>48 + 7 = 55</answer>
Therefore, the final equation is:
<answer>3 * 16 + 7</answer>
```

The trade-off: format collapsed to 0%. The model closes `</think>` immediately and reasons outside the tags. And the arithmetic is still unreliable (`5 * 4 / 6 = 4`).

### 5. More tries per problem: more signal, but no clear accuracy gain
**Ablation B** used 16 tries per problem at the same compute (2 problems × 16 per step). The no-signal fraction fell from 65% to **20%** and training reward rose (5% → 12%). Test accuracy was 14.5%: lower than Ablation A's seed-42 run, but almost identical to its seed-7 run (15.5%, p = 0.89). So the apparent drop is most likely **run-to-run variation**, not an effect of 16 tries.

### 6. Results vary a lot between seeds
Rerunning Ablation A with a different seed gave **15.5% instead of 25.5%** (p = 0.018), with the same data, settings and problems. Only the training randomness changed. The direction of the effect held on both seeds (above Day 2, longer answers, more self-checking), but the size did not. Any single-seed comparison in this project should be read with that in mind.

---

## GRPO from scratch

`notebooks/Day3_GRPO_From_Scratch.ipynb` re-implements the GRPO update in about 40 lines of PyTorch: group sampling, advantages, per-token log-probabilities, the clipped loss, and one optimizer step. It then **measures** the effect:

- In one update, **8 of 8 answers** moved in the direction their advantage asked for.
- Every token is nudged, so **long answers move most** (a 256-token wrong answer dropped 12.3 in log-probability; short ones 3–5). This explains why answers shrank on Day 2, where long answers were mostly cut off and wrong, and grew in Ablation A, where long answers were often right.
- A 20-step training loop with my own code reproduced TRL's trends (format 0.62 → 0.88, length 150 → 90).

---

## Training curves

| Day 2 (format weight 0.2) | Ablation A (format weight 0) |
|---|---|
| ![Day 2 training curves](results/day2_training_curves.png) | ![Ablation A training curves](results/ablationA_training_curves.png) |

| Ablation A, seed 7 | Ablation B (16 tries) |
|---|---|
| ![Ablation A seed 7 training curves](results/ablationA_seed7_training_curves.png) | ![Ablation B training curves](results/ablationB_training_curves.png) |

| My own GRPO loop (Day 3) |
|---|
| ![From-scratch GRPO curves](results/day3_from_scratch_curves.png) |

---

## Limitations

- **Few seeds.** Two seeds of the best setup differed by 10 points (25.5% vs 15.5%); every other run has a single seed. Firm conclusions need 3+ seeds per setting.
- **One task and one model size.** The findings may not transfer to other tasks or larger models.
- **Format vs accuracy trade-off is unresolved.** The best run ignores the requested output structure.
- **The "aha" metric is crude.** It counts phrases like "wait" and "recheck", not actual verification.

## What I would try next

- Reward format **only when the answer is correct**, to recover structure without crowding out reasoning
- Drop the std normalisation (as in Dr. GRPO) or filter zero-signal groups (as in DAPO's dynamic sampling)
- 3+ seeds per setting (the seed-7 rerun showed why), and a second task such as GSM8K

---

## Repository structure

```
├── README.md
├── LOG.md                    ← day-by-day experiment log with all outputs and reasoning
├── requirements.txt
├── src/
│   ├── countdown_core.py     ← problem generator, safe evaluator, reward functions
│   └── test_rewards.py       ← 23 unit tests for the reward functions
├── notebooks/
│   ├── Day1_Countdown_Baseline.ipynb
│   ├── Day2_first_GRPO_Training_run.ipynb
│   ├── Day3_AblationA_No_Format_Kaggle.ipynb
│   ├── Day3_GRPO_From_Scratch.ipynb
│   ├── Day4_AblationB.ipynb
│   └── Day5_AblationA_Seed7.ipynb
└── results/                  ← training curves and baseline screenshots
```

## How to run

1. Run the reward tests locally:
   ```
   cd src
   python test_rewards.py      # expects 23/23 passed
   ```
2. Open any notebook in **Kaggle** (Accelerator: GPU T4 x2, Internet: On) or **Colab** (T4 GPU) and run the cells in order. Each notebook explains its own steps.
3. For the 150-step runs on Kaggle, use **Save Version → Save & Run All (Commit)** so training continues in the background.

---

## References

- Shao et al., *DeepSeekMath* (introduces GRPO), 2024: [arXiv:2402.03300](https://arxiv.org/abs/2402.03300)
- DeepSeek-AI, *DeepSeek-R1*, 2025: [arXiv:2501.12948](https://arxiv.org/abs/2501.12948)
- Liu et al., *Understanding R1-Zero-Like Training: A Critical Perspective* (Dr. GRPO), 2025: [arXiv:2503.20783](https://arxiv.org/abs/2503.20783)
- Yu et al., *DAPO*, 2025: [arXiv:2503.14476](https://arxiv.org/abs/2503.14476)
- Jiayi Pan et al., [TinyZero](https://github.com/Jiayi-Pan/TinyZero)
- Philipp Schmid, [Mini-R1: Reproduce DeepSeek R1 "aha moment"](https://www.philschmid.de/mini-deepseek-r1)
- Hugging Face [TRL](https://github.com/huggingface/trl)
