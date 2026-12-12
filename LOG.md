# Project Log: Reproducing DeepSeek-R1-Zero (GRPO) on Countdown

---

## Day 1: Baseline and choosing the model

**Settings:** Qwen/Qwen2.5-0.5B-Instruct, greedy decoding for the baseline and temperature 1.0 for the group signal check, max 512 tokens, 8 samples per problem, 200 test problems.

**Numbers (0.5B):**
```json
{
  "model": "Qwen/Qwen2.5-0.5B-Instruct",
  "accuracy": 0.025,
  "format_rate": 0.025,
  "avg_tokens": 92.555,
  "aha_rate": 0.0,
  "hit_max_tokens": 0.055
}
```
Ran in 120 s. These are the values on the basic Qwen model.

**Failure types (from Step 8):** mostly format failures like `</th>`, or missing the entire answer tag. Only a few cases had the correct output but the wrong format. A few cases reused some numbers, and in some cases an extra number that wasn't part of the given set was used to get to the target.

**Group signal check:**
```
all wrong: 47 | all right: 0 | MIXED (useful for GRPO): 3  out of 50
pass@8 = 0.06   (at least one of 8 samples correct)
```

**Result:** out of 50, only 3 were mixed, which were useful for GRPO, and the rest were all wrong.

**Conclusion:** using Qwen/Qwen2.5-0.5B-Instruct would only give us 3 out of 50 problems to improve upon, which wouldn't mean much change if we look at the bigger picture, so let's switch to Qwen/Qwen2.5-1.5B-Instruct.

**Next step / new decision:** switch to Qwen/Qwen2.5-1.5B-Instruct.

### Trying Qwen/Qwen2.5-1.5B-Instruct

**Numbers (1.5B):**
```json
{
  "model": "Qwen/Qwen2.5-1.5B-Instruct",
  "accuracy": 0.045,
  "format_rate": 0.36,
  "avg_tokens": 160.45,
  "aha_rate": 0.0,
  "hit_max_tokens": 0.095
}
```
Ran in 192 s.

**Result:**
```
all wrong: 35 | all right: 0 | MIXED (useful for GRPO): 15  out of 50
pass@8 = 0.30   (at least one of 8 samples correct)
```

**Conclusion:** about 15 of 50 problems can be improved using GRPO, which makes Qwen/Qwen2.5-1.5B-Instruct a good model to work with.

**Improvements observed (0.5B → 1.5B):** accuracy 2.5% → 4.5%, format rate 2.5% → 36%, mixed groups 3 → 15, pass@8 0.06 → 0.30.

---

## Day 2: Training the Qwen 1.5B

**Reward scaling:** 0.2 for every answer that gets the format right and 1 for every correct answer.

**Aim:** in GRPO we are not feeding the model exactly what it needs to do. We give it a set of instructions and a set of numbers, and for each problem it needs to search its way. Each problem gets eight tries, each of the eight tries is scored individually by the reward function, and the tries that score above their group's average are made more likely.

**Settings:** 150 steps, LoRA r=16, learning rate 1e-5, 8 tries, beta=0, training time about 75 min.

- Each step uses 4 problems, and each problem has 8 tries, so 32 tries per step
- 150 steps = 150 updates = 600 problems (0.3 of the 2,000-problem training set)

**Numbers (200 test problems, greedy):**
```
metric             before    after
accuracy            0.045    0.095
format_rate         0.360    1.000
avg_tokens        160.450   65.205
aha_rate            0.000    0.000
hit_max_tokens      0.095    0.000
```

**Conclusion:**

1. The accuracy roughly doubled (9 → 19 of 200 problems). It could have been better, but it plateaued because most groups stopped giving a learning signal. (Fisher's exact test, untrained vs Day 2: p = 0.076, so the gain is suggestive, not conclusive.)
2. Coming to format rate, it increased to 100%, which is phenomenal, but when we look at the tokens used, token usage dropped (160 → 65). Our model went from thinking longer to thinking less.
3. It can be seen in the outputs that the model is not thinking but rather following a fixed ritual to get to an answer. Example: `(20 - 7) * 2 = 29`, which actually equals 26.
4. Basically, the model maximised the rewards it could get and dropped the rewards it couldn't reach. Mainly, it maximised the format reward because it understood the format reward could easily be achieved by getting the tags right. With each output it perfected the tags, but its arithmetic barely improved.
5. **Zero-signal groups: 2.5% → 65%.** At the start of training some groups had correct formats while others didn't, so each group had something to teach, and only 2.5% of groups were zero-signal groups (meaning they had nothing to teach). But by the end, every try had perfect tags and most were wrong, so all 8 tries in a group often scored the same and there was nothing left to learn from.

This is an example of a mild form of reward hacking. With GRPO the model should become more habitual at searching, but this model became more habitual at guessing the likely answer.

---

## Day 3: Overcoming the errors

### Part 1: Ablation A (format reward removed)

- First, we run the exact same notebook as Day 2, but reduce the format weight from 0.2 to 0 (meaning there's no reward for getting the right format). Maybe removing the easy reward will stop the ritual.
- **My prediction:** now that the groups don't have an easy reward to rely on, I feel we would see an increase in searching, and the zero-signal groups may decrease from 65%.

**Aim:** on Day 2 the model maximised the easy format reward and shrank its reasoning into a ritual. This run tests whether removing the format reward changes that. One change only: `reward_weights` went from `[0.2, 1.0]` to `[0.0, 1.0]`. Format was still measured, but no longer rewarded.

**Settings:** Qwen2.5-1.5B-Instruct + LoRA (r=16), learning rate 1e-5, 8 tries per problem, 32 answers per step, 150 steps, beta=0, max 512 tokens, same problems and seeds as Day 2. Training time: [fill in].

**Results (200 held-out test problems, greedy decoding):**
```
metric            untrained    Day 2  Ablation A
accuracy              0.045    0.095       0.255
format_rate           0.360    1.000       0.000
avg_tokens          160.450   65.205     250.285
aha_rate              0.000    0.000       0.040
hit_max_tokens        0.095    0.000       0.060
```
Solved: 9 → 19 → **51** of 200. The 95% ranges are 6.2–14.4% (Day 2) vs 20.0–32.0% (Ablation A), so they don't overlap. Fisher's exact test, Day 2 vs Ablation A: **p < 0.0001**.

**Training curves (first 10 → last 10 steps):**

| | first 10 | last 10 |
|---|---|---|
| Correctness (sampled) | 0.050 | 0.059 |
| Format | 0.412 | 0.131 |
| Zero-signal groups | 0.675 | 0.650 |
| Length | 163 | 220 tokens |

**Conclusions:**

- Accuracy rose 2.7× over Day 2 (9.5% → 25.5%). The format reward had been holding the model back.
- **Why:** because rewards are divided by the group's std, even a 0.2 format difference became a full-strength push (my Day 3 A2 finding). On Day 2 that made the model shorten its reasoning to satisfy the tags. Without the format reward, the only way to earn reward was to solve the problem, so answers that explored more were reinforced.
- Answers got longer (65 → 250 tokens), the opposite of Day 2. Long answers now often led to correct solutions, so length was rewarded instead of punished.
- Search behaviour appeared for the first time (aha rate 0% → 4%). Examples: for `[5, 4, 6] → 4` it tries an answer, says *"This doesn't work either"*, and tries again. For `[3, 7, 16] → 55` it builds the answer step by step (3 × 16 = 48, then + 7).
- **Training signal:** about 65% of groups had zero signal throughout, because only correctness counted and most groups were all wrong. The learning came from the roughly 35% of groups that were mixed.

**Caveats:**

- Format collapsed to 0%. The model closes `</think>` immediately and reasons outside the tags. Accuracy improved at the cost of following the requested structure.
- The arithmetic is still unreliable: `5 * 4 / 6 = 4`, and it invents a 2 in `(16 × 2) + 6 − 2`. Searching isn't the same as checking.
- Sampled training correctness barely moved (5% → 6%), but greedy test accuracy jumped to 25.5%. Training mostly improved the model's single most likely answer.
- One run, one seed.

**Prediction check:** searching did increase (aha rate 0% → 4%, answers 65 → 250 tokens), so that part was right. But the zero-signal groups did not decrease. They stayed around 65%, because without format there was only correctness left to differ on, and most groups were all wrong.

### Part 2: GRPO from scratch

In the previous days we used a single line (`trainer.train()`) to train the model. Now we perform GRPO step by step, checking that my own code behaves like TRL did on Day 2 (doing what TRL did in one line).

**Settings:** 1.5B + LoRA, same reward function as Day 2, same problems, learning rate 5e-5 for the A5 demo and 1e-5 for Part C, max 256 tokens (Day 2 used 512). Part C = 20 steps × 2 problems × 8 tries.

The entire process is divided into the following steps.

**A1 (ask the model 8 times):** pick a problem and let the model answer it eight times. Try different problems until the eight tries get different rewards, because only then can the model learn something. If all the rewards are identical, no learning is involved.

Output:
```
[11, 19, 19] -> 11 rewards: [0.2, 0.2, 0.0, 0.0, 0.0, 0.2, 0.2, 0.0]
--- try 0: reward 0.2 | 71 tokens
<think>Using the numbers 11, 19, 19, we need to create a valid equation that equals 11 while correctly using all three numbers exactly once. The operation available is multiplication (+, -, *, /).</think> <answer>(19 - 19) * 11 = 11</answer>
--- try 1: reward 0.2 | 60 tokens
<think>     We need to use the numbers [11, 19, 19] exactly once and with basic arithmetic operations (+, -, *, /).   </think>   <answer>(11 - 19) / 19 = 11</answer>
--- try 2: reward 0.0 | 37 tokens
<think> Let's think through this step by step. We need to use each number exactly once and come up with an equation that equals 11 using basic arithmetic operations. </think>
--- try 3: reward 0.0 | 108 tokens
<think> The problem requires us to use the numbers 1, 2, 3, 4, 5, 6, 7, 8, and 9 exactly once each, along with basic arithmetic operations (+, -, *, /), to make the number 1, 2, or 3. Given the digits, we can consider all possible combinations. One valid combination that meets the criteria is: (8/2)
--- try 4: reward 0.0 | 256 tokens
<think>Let's approach this step by step using the numbers provided and the requirements:</think> There are only two 19's available, and we can't use a number more than once. Therefore, we need to use one of these numbers in the multiplication or subtraction that will equal 11. - If we try 19 * 1, it
--- try 5: reward 0.2 | 66 tokens
<think>  The task is to create an equation using the numbers 11, 19, and 19 exactly once, with the operations +, -, *, and /, and each number must be used exactly once. </think> <answer>(19 + 19) / 11</answer>
--- try 6: reward 0.2 | 118 tokens
<think>Let's consider using the numbers 11, 19, 19 to create an equation that equals 11. Since we're using each number exactly once and basic arithmetic operations (+, -, *, /), one strategy could be to use division and subtraction. We can start by trying to subtract a number from 19 and then divide
--- try 7: reward 0.0 | 130 tokens
<think>Let's consider using the 11, 19, and 19 numbers exactly once. We can try grouping and combining them using addition and multiplication.</think> <br /> <think>First, let's try combining 11 and 19: (11 + 9) * 19</think> <br /> <think>To simplify further, let's break it down: (11 + 9) is 20, and
```

**A2 (score and compare):** each answer gets a reward from the reward function. Its advantage is positive if the reward is above the group average and negative if below.
```
group mean = 0.100, group std = 0.107

 try  reward  advantage
   0    0.20       0.93
   1    0.20       0.93
   2    0.00      -0.93
   3    0.00      -0.93
   4    0.00      -0.93
   5    0.20       0.93
   6    0.20       0.93
   7    0.00      -0.93
```

**A3 (how confident the model is in each word):** for every word the model wrote, there was a confidence level. Adding these up over the entire answer gives one number that represents how likely the model thought that answer was. These numbers are negative, so closer to zero means more likely, e.g. −40 is more likely than −90.
```
log-prob of each answer BEFORE the update: [-48.8, -27.2, -25.4, -92.2, -251.4, -32.1, -77.4, -83.9]
```

**A4 (updates):** every word in an answer with positive advantage gets its confidence raised a slight bit, and every word in an answer with negative advantage gets it lowered a slight bit. If the advantage is bigger, we push harder. We also introduce a speed limit (clipping) so that one update can't change a huge chunk. These are the entire GRPO learning rules. In this run the ratio was 1, so clipping never triggered (one update per sample).

**A5 (the proof):** this is the most important cell. It records each answer's confidence (A3), does one update, and records the confidence again.
- Answers with positive advantage should show a positive change (more likely now)
- Answers with negative advantage should show a negative change (less likely now)

```
loss = 0.2386

 try  reward    adv  logp before  logp after   change  direction
   0    0.20   0.93       -48.79      -45.46    3.340  as intended
   1    0.20   0.93       -27.16      -22.89    4.273  as intended
   2    0.00  -0.93       -25.37      -30.08   -4.707  as intended
   3    0.00  -0.93       -92.25      -97.99   -5.738  as intended
   4    0.00  -0.93      -251.42     -263.71  -12.292  as intended
   5    0.20   0.93       -32.14      -28.79    3.350  as intended
   6    0.20   0.93       -77.35      -73.99    3.366  as intended
   7    0.00  -0.93       -83.87      -91.69   -7.818  as intended

8 of 8 pushed answers moved in the direction their advantage asked for
```

**Part B: the speed limit, on paper.** Four made-up cases test the clipping rule. The lesson: clipping stops the model from over-rewarding itself, but it never softens a punishment. Mistakes always get fully corrected.
```
ratio 1.5  adv +1  unclipped +1.50  clipped +1.20  ->  used +1.20  (CLIPPED)
ratio 0.5  adv +1  unclipped +0.50  clipped +0.80  ->  used +0.50  (unclipped)
ratio 0.5  adv -1  unclipped -0.50  clipped -0.80  ->  used -0.80  (CLIPPED)
ratio 1.5  adv -1  unclipped -1.50  clipped -1.20  ->  used -1.50  (unclipped)
```

**Part C:** the same steps as A1–A5, repeated 20 times with my code instead of TRL's. It's far too short to improve much. The point is to see my code move the same numbers in the same direction as Day 2: format rising, length shrinking.
```
step  1 | reward 0.188 | format 0.62 | correct 0.06 | zero-signal 0.00 | length 150.6 |   32s
step  2 | reward 0.138 | format 0.69 | correct 0.00 | zero-signal 0.00 | length 120.9 |   64s
step  3 | reward 0.125 | format 0.62 | correct 0.00 | zero-signal 0.00 | length 131.1 |   96s
step  4 | reward 0.225 | format 0.50 | correct 0.12 | zero-signal 0.00 | length  85.1 |  128s
step  5 | reward 0.213 | format 0.75 | correct 0.06 | zero-signal 0.00 | length  96.8 |  161s
step  6 | reward 0.238 | format 0.88 | correct 0.06 | zero-signal 0.00 | length  67.1 |  179s
step  7 | reward 0.175 | format 0.88 | correct 0.00 | zero-signal 0.50 | length  73.2 |  201s
step  8 | reward 0.188 | format 0.62 | correct 0.06 | zero-signal 0.00 | length  74.2 |  235s
step  9 | reward 0.150 | format 0.75 | correct 0.00 | zero-signal 0.00 | length  76.4 |  258s
step 10 | reward 0.150 | format 0.75 | correct 0.00 | zero-signal 0.00 | length 110.4 |  291s
step 11 | reward 0.350 | format 0.81 | correct 0.19 | zero-signal 0.00 | length  65.3 |  310s
step 12 | reward 0.163 | format 0.81 | correct 0.00 | zero-signal 0.00 | length  75.6 |  339s
step 13 | reward 0.350 | format 0.81 | correct 0.19 | zero-signal 0.00 | length  56.8 |  361s
step 14 | reward 0.163 | format 0.81 | correct 0.00 | zero-signal 0.00 | length  87.2 |  390s
step 15 | reward 0.175 | format 0.88 | correct 0.00 | zero-signal 0.50 | length  90.7 |  421s
step 16 | reward 0.238 | format 0.88 | correct 0.06 | zero-signal 0.00 | length  84.7 |  449s
step 17 | reward 0.138 | format 0.69 | correct 0.00 | zero-signal 0.00 | length 124.8 |  483s
step 18 | reward 0.175 | format 0.88 | correct 0.00 | zero-signal 0.00 | length  98.0 |  517s
step 19 | reward 0.238 | format 0.88 | correct 0.06 | zero-signal 0.00 | length  83.1 |  546s
step 20 | reward 0.425 | format 0.88 | correct 0.25 | zero-signal 0.00 | length  94.0 |  580s
```

**Conclusion:**

- Starting from A1, all eight answers were wrong, so the rewards differed only on format. This update could only teach tags, not solving.
- Coming to A2, the big observation was that a 0.2 reward difference led to an advantage of ±0.93. Dividing by the group std turned a small 0.2 difference into a full-strength push. So a weight of 0.2 didn't make format a small reward, which explains why format dominated on Day 2, where mostly none of the tries got the right answer.
- A5: 8 of 8 answers moved as intended. Longer answers moved more in total (try 4: 256 tokens, −12.3), because every token gets nudged. Long answers were mostly wrong, which is one reason answers got shorter on Day 2.
- Part C: my code repeats the patterns of Day 2.
  - Format: 0.62 → 0.88, rising, just like Day 2.
  - Length: 150 → about 90, shrinking, just like Day 2.
  - Correctness: jumps between 0 and 0.25. Each step has only 16 answers, so that's noise, not learning. I'm not counting the 0.25.
  - Zero-signal: mostly 0, because format hadn't saturated yet (20 steps here vs 150 on Day 2).

---

## Day 4: Ablation B (16 tries per problem)

Day 3 was all about reducing the dominance caused by the format reward, which we did by reducing it from 0.2 to 0. On Day 4 we increase the number of tries each problem gets. Earlier, each step had 4 problems and each problem got 8 tries, so 32 tries. Now we change it a little: each step has 2 problems and each problem gets 16 tries, yet the tries per step stay the same (32).

One change from Ablation A: 8 → 16 tries per problem. The format reward stays at 0.

**Settings:** same as Ablation A, except `num_generations=16`. 150 steps, so 300 distinct problems.

**Results (200 test problems, greedy):**
```
metric            untrained    Day 2  Ablation A  Ablation B
accuracy              0.045    0.095       0.255       0.145
format_rate           0.360    1.000       0.000       0.000
avg_tokens          160.450   65.205     250.285     187.750
aha_rate              0.000    0.000       0.040       0.050
hit_max_tokens        0.095    0.000       0.060       0.045
```

| | Ablation A (8 tries) | Ablation B (16 tries) |
|---|---|---|
| Solved (of 200) | 51 (range 20.0–32.0%) | 29 (range 10.3–20.0%) |
| Zero-signal groups, last 10 steps | 65% | 20% |
| Training correctness, first → last 10 steps | 5% → 6% | 5% → 12% |

**Conclusions:**

- A positive decrease in the zero-signal groups: they fell from 65% to 20%. With 16 tries, each problem usually gets the right answer at least once, so the all-wrong groups, which can't teach the model anything, became much rarer.
- The training correctness also rose properly this time: 5% in the first 10 steps and about 12% in the last 10.
- But a concern remains: accuracy dropped from 25.5% to 14.5% (51 → 29 of 200). Fisher's exact test gives p = 0.008, so the drop is unlikely to be luck alone. One reason could be the number of distinct problems dropping from 600 to 300. Earlier we had four problems per step, leading to 600 problems, but now we only have two per step, leading to only 300, which is half what we had before.
- Bigger pushes on lucky answers: in a group of 16 with one correct answer, that answer gets an advantage of about +3.75. If it was right by luck with bad reasoning, that gets strongly reinforced.
- One seed per run, so part of the gap could be chance. Checking with a seed-7 rerun of Ablation A.

**Takeaway:** more tries gave more learning signal but lower test accuracy. With fixed compute, variety of problems mattered more than depth per problem.

---

## Day 5: Ablation A again, with a different seed

Ablation A (format weight 0) was my best run, but it was only one run. Training is random (which answers get sampled), so I reran the exact same notebook with only the seed changed: `seed=42` → `seed=7`. Same problems, same settings, 150 steps. It took about 2 hours on Kaggle.

**Results (200 test problems, greedy):**
```
metric            untrained    Day 2  A seed 42  A seed 7
accuracy              0.045    0.095      0.255     0.155
format_rate           0.360    1.000      0.000     0.000
avg_tokens          160.450   65.205    250.285   287.665
aha_rate              0.000    0.000      0.040     0.065
hit_max_tokens        0.095    0.000      0.060     0.115
```

**Training curves (first 10 → last 10 steps):**

| | first 10 | last 10 |
|---|---|---|
| Correctness (sampled) | 0.069 | 0.103 |
| Format | 0.475 | 0.378 |
| Zero-signal groups | 0.575 | 0.475 |
| Length | 178 | 274 tokens |

**Significance (Fisher's exact test):**
- Seed 42 vs seed 7 (51 vs 31 of 200): p = 0.018, so the two runs really differ.
- Day 2 vs seed 7 (19 vs 31): p = 0.096
- Day 2 vs both Ablation A seeds together (19/200 vs 82/400): p = 0.0005
- Seed 7 vs Ablation B (31 vs 29): p = 0.89, no real difference

**Conclusions:**
- Same setup, different seed, and accuracy went from 25.5% to 15.5%. So results vary a lot from run to run, and my seed-42 number was on the lucky side.
- But the direction held: on both seeds, removing the format reward beat Day 2 (9.5%), answers got longer (250 and 288 tokens) and self-checking went up (4% and 6.5%). So the main finding stands; only its size is uncertain.
- This changes my Ablation B conclusion. B's 14.5% is basically the same as seed 7's 15.5%, so B's "drop" from 25.5% was probably seed luck, not the 16 tries.
- The search behaviour is clearer this time. For `[6, 13, 8] -> 15` it tries `(13 - 6) * 8 = 56`, then `(8 + 6) * 13 = 182`, says "this also doesn't work", and lands on `(13 - 6) + 8 = 15`. For `[9, 7, 11] -> 13` it even writes "Let's verify" and checks each step.
- Still unreliable arithmetic: `(12 - 6) * 12` claimed to equal 6, `(11 * 2) - 3` invents a 3, and `(14 * 2) - 18 + 14` uses 14 twice.
- More answers hit the 512-token limit (11.5%), so longer thinking also means more rambling.

**Takeaway:** never trust one run. The format-reward finding survived a second seed, but the exact numbers didn't, and one of my earlier conclusions (Ablation B) turned out to be noise.
