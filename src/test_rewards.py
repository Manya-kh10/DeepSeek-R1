from countdown_core import format_reward, correctness_reward

W = lambda think, ans: f"<think>{think}</think>\n<answer>{ans}</answer>"
nums, target = [3, 5, 7], 22

# each case: (name, model output, expected format reward, expected correctness reward)
# so if the answer is wrong but the format is right = 1, 0
cases = [
  ("correct", W("try 3*5", "3*5+7"), 1, 1),
  ("correct w/ = target", W("x", "3*5+7 = 22"), 1, 1),
  ("correct, brackets", W("x", "(7+5)*3-14"), 1, 0),   # uses 14 -> wrong numbers
  ("wrong value", W("x", "3+5+7"), 1, 0),
  ("number reused", W("x", "3*5+7+3-3"), 1, 0),
  ("number missing", W("x", "3*7+1"), 1, 0),
  ("extra number", W("x", "3*5+7*1"), 1, 0),
  ("no think", "<answer>3*5+7</answer>", 0, 1),
  ("no answer tag", "<think>x</think> 3*5+7", 0, 0),
  ("text in answer", W("x", "The answer is 3*5+7"), 1, 0),
  ("code injection", W("x", "__import__('os')"), 1, 0),
  ("unary minus", W("x", "-3+5*5"), 1, 0),
  ("decimal", W("x", "3*5+7.0"), 1, 0),
  ("power op", W("x", "3**2+5+7"), 1, 0),
  ("div by zero", W("x", "3/(5-5)+7"), 1, 0),
  ("empty answer", W("x", ""), 0, 0),
  ("trailing text after answer", W("x", "3*5+7") + " hope this helps", 0, 1),
  ("two answers, last counts", W("x", "1+1") + "<answer>3*5+7</answer>", 0, 1),
  ("order changed", W("x", "7+5*3"), 1, 1),
  ("garbage", "asdf", 0, 0),
  # my own cases
  ("text before the answer", "hope the answer is right" + W("X", "3*5+7"), 0, 1),
  ("incomplete tags", "<think> 3*5+7 </answer", 0, 0),   # broken tag, so the checker finds no answer to read
  ("two answers, last one wrong", W("X", "3*5+7") + "<answer>3+5+7</answer>", 0, 0),
]

if __name__ == "__main__":
    fails = 0
    for name, c, fr, cr in cases:
        got = (format_reward(c), correctness_reward(c, nums, target))
        if got != (fr, cr):
            fails += 1
            print("FAIL", name, got, "expected", (fr, cr))
    print(f"{len(cases) - fails}/{len(cases)} passed")