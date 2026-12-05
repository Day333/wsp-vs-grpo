"""Frozen before held-out execution. No access to labels when constructing interventions."""
MODELS = ('qwen2.5-0.5b-instruct', 'qwen3-0.6b', 'qwen3.5-0.8b')
TASKS = ('gsm8k', 'math', 'boolq', 'arc_challenge')
METHODS = ('eos_minus1', 'eos_plus1', 'constrained', 'prompt')
ANSWER_RESERVE = {'gsm8k': 64, 'math': 128, 'boolq': 64, 'arc_challenge': 64}
EXTRA_PROMPT = {
    'gsm8k': 'The answer block must contain only one number, with no units or explanation.',
    'math': 'The answer block must contain only one final mathematical expression, with no explanation.',
    'boolq': 'The answer block must contain exactly true or false, with no explanation.',
    'arc_challenge': 'The answer block must contain exactly one available option letter, with no option text or explanation.',
}


def strengthened_prompt(original, task):
    return original + ('\n\nFinish your reasoning before writing the final answer. '
        'Write exactly one answer block and close it before ending your turn. '
        'Use this structure (bracketed text is a placeholder, not an answer):\n'
        '<reasoning>\n[reasoning]\n</reasoning>\n<answer>\n[final answer]\n</answer>\n'
        + EXTRA_PROMPT[task] + ' Do not write anything after </answer>.')


def config_name(model, task):
    return task if model == MODELS[0] else model + '/' + task


def jobs():
    return [(m, t, b) for m in MODELS for t in TASKS for b in METHODS]
