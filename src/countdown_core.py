import ast
import random
import re

# ---------- 1. Problem generator ----------
# We build a random expression from the numbers FIRST, then use its result as the target.
# That guarantees every problem has at least one solution.

OPS = ["+", "-", "*", "/"]


def make_problem(rng, n_numbers=3, lo=1, hi=20, max_target=100):
    while True:
        nums = [rng.randint(lo, hi) for _ in range(n_numbers)]
        order = nums[:]
        rng.shuffle(order)
        expr = str(order[0])
        value = order[0]
        ok = True
        for x in order[1:]:
            op = rng.choice(OPS)
            if op == "/":
                if x == 0 or value % x != 0:
                    ok = False
                    break
                value = value // x
            elif op == "+":
                value = value + x
            elif op == "-":
                value = value - x
            else:
                value = value * x
            expr = f"({expr} {op} {x})"
        if ok and 1 <= value <= max_target:
            return {"nums": nums, "target": value, "solution": expr}


# ---------- 2. Safe evaluation (never use eval() on model output) ----------

ALLOWED_BINOPS = {ast.Add: lambda a, b: a + b,
                  ast.Sub: lambda a, b: a - b,
                  ast.Mult: lambda a, b: a * b,
                  ast.Div: lambda a, b: a / b}


def _eval_node(node, used):
    if isinstance(node, ast.Expression):
        return _eval_node(node.body, used)
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        used.append(node.value)
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in ALLOWED_BINOPS:
        left = _eval_node(node.left, used)
        right = _eval_node(node.right, used)
        return ALLOWED_BINOPS[type(node.op)](left, right)
    raise ValueError("not allowed")


def safe_eval(equation):
    """Returns (value, numbers_used) or raises ValueError."""
    tree = ast.parse(equation, mode="eval")
    used = []
    value = _eval_node(tree, used)
    return value, used


# ---------- 3. Reward functions ----------

FORMAT_RE = re.compile(r"^\s*<think>.+?</think>\s*<answer>.+?</answer>\s*$", re.DOTALL)
ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)


def format_reward(completion):
    """1.0 if the output is exactly <think>...</think><answer>...</answer>, else 0.0"""
    if not FORMAT_RE.match(completion):
        return 0.0
    # Exactly one of each tag. Without this, "<answer>a</answer><answer>b</answer>" passes the regex.
    for tag in ("<think>", "</think>", "<answer>", "</answer>"):
        if completion.count(tag) != 1:
            return 0.0
    return 1.0


def extract_answer(completion):
    m = ANSWER_RE.findall(completion)
    if not m:
        return None
    ans = m[-1].strip()
    # Allow "expr = target" style answers: keep only the left side
    if "=" in ans:
        ans = ans.split("=")[0].strip()
    return ans


def correctness_reward(completion, nums, target):
    """1.0 if the answer is a valid equation that uses each given number exactly once and hits the target."""
    ans = extract_answer(completion)
    if ans is None:
        return 0.0
    if not re.fullmatch(r"[\d\s+\-*/().]+", ans):
        return 0.0
    try:
        value, used = safe_eval(ans)
    except (ValueError, SyntaxError, ZeroDivisionError, RecursionError):
        return 0.0
    if sorted(used) != sorted(nums):
        return 0.0
    return 1.0 if abs(value - target) < 1e-6 else 0.0
