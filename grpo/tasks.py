"""Task prompts, data fields and final-answer grading (protocol explicit-final-v2).

The same grading gives the training reward and the evaluation score. An answer is
graded only when one explicit final answer can be extracted; otherwise it is
"unparsed" and counts as wrong.
"""

import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from functools import lru_cache

TASKS = ("gsm8k", "math", "boolq", "arc_challenge")
GRADING_PROTOCOL = "explicit-final-v2"
NUMBER = re.compile(r"[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)(?:/[+-]?\d+)?")
XML = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
FORMAT = re.compile(r"\s*<reasoning>(.*?)</reasoning>\s*<answer>(.*?)</answer>\s*", re.DOTALL)
ANSWER_CUE = re.compile(r"\b(?:the\s+)?(?:final\s+)?(?:numerical\s+)?answer\s*(?:is\b\s*:?|:)\s*", re.IGNORECASE)
CONCLUSION_CUE = re.compile(
    r"(?:\A|\n\s*\n)\s*(?:Therefore|Thus|Hence|So|Consequently|In conclusion)\b[,\s:]*",
    re.IGNORECASE,
)
GSM8K_PROMPT = (
    "Solve the math problem carefully. Show your reasoning, then give one final numerical answer.\n"
    "Use this format:\n<reasoning>\nYour reasoning\n</reasoning>\n"
    "<answer>\nThe final number only\n</answer>"
)
TASK_REQUIREMENTS = {
    "math": "Solve the math problem carefully. Give one final mathematical expression, using LaTeX when needed.",
    "boolq": "Read the passage and answer the question. The final answer must be true or false.",
    "arc_challenge": "Answer the science multiple-choice question. The final answer must be one option letter, such as A.",
}


@dataclass(frozen=True)
class Score:
    correct: bool
    formatted: bool
    parsed: bool
    correctness_reward: float
    format_reward: float

    @property
    def total(self) -> float:
        return self.correctness_reward + self.format_reward


def system_prompt(task):
    if task == "gsm8k":
        return GSM8K_PROMPT
    return (TASK_REQUIREMENTS[task] + " Show your reasoning, then use this format:\n"
            "<reasoning>\nYour reasoning\n</reasoning>\n<answer>\nYour final answer only\n</answer>")


def number(value):
    value = value.strip().removeprefix("$").strip()
    if len(value) > 64 or not NUMBER.fullmatch(value):
        return None
    value = value.replace(",", "")
    try:
        if "/" in value:
            numerator, denominator = value.split("/")
            return Fraction(Decimal(numerator)) / Fraction(Decimal(denominator))
        return Fraction(Decimal(value))
    except (InvalidOperation, ZeroDivisionError, ValueError):
        return None


def gold_answer(solution):
    if solution.count("####") != 1:
        raise ValueError("GSM8K solution must contain exactly one #### final answer")
    answer = solution.split("####")[1].strip()
    if number(answer) is None:
        raise ValueError(f"Invalid GSM8K answer: {answer!r}")
    return answer


def row_fields(raw, task):
    """Question text and gold answer of one raw dataset row."""
    if task == "gsm8k":
        return raw["question"], gold_answer(raw["answer"])
    if task == "math":
        boxes = boxed_answers(raw["solution"])
        if not boxes:
            raise ValueError("MATH solution has no boxed/fbox final answer")
        return raw["problem"], boxes[-1]
    if task == "boolq":
        if not isinstance(raw["answer"], bool):
            raise ValueError("BoolQ answer must be Boolean")
        return "Passage:\n" + raw["passage"] + "\n\nQuestion: " + raw["question"], str(raw["answer"]).lower()
    if task == "arc_challenge":
        choices = raw["choices"]
        labels = [str(label) for label in choices["label"]]
        if str(raw["answerKey"]) not in labels:
            raise ValueError("ARC answer does not match an option")
        canonical = [chr(65 + index) for index in range(len(labels))]
        options = "\n".join(f"{label}. {text}" for label, text in zip(canonical, choices["text"], strict=True))
        return raw["question"] + "\n\nOptions:\n" + options, canonical[labels.index(str(raw["answerKey"]))]
    raise ValueError(f"Unsupported task: {task}")


def completion_text(completion):
    if isinstance(completion, str):
        return completion
    if not isinstance(completion, list):
        raise TypeError("Expected text or a conversational completion")
    return "".join(message["content"] for message in completion if message.get("role") == "assistant")


def reasoning_text(text):
    parts = re.findall(r"<reasoning>(.*?)</reasoning>", text, re.DOTALL)
    return parts[0].strip() if len(parts) == 1 else None


def boxed_answers(text):
    answers = []
    for match in re.finditer(r"\\(?:boxed|fbox)\b\s*", text):
        if match.end() >= len(text):
            continue
        if text[match.end()] != "{":
            # The original MATH training split includes '\\boxed 2$' and '\\boxed 9$'.
            unbraced = re.split(r"\$|\\\)|\\\]|\n", text[match.end():], maxsplit=1)[0].strip()
            if unbraced:
                answers.append(unbraced)
            continue
        start, depth = match.end() + 1, 1
        for index in range(start, len(text)):
            if text[index] in "{}" and (index == 0 or text[index - 1] != "\\"):
                depth += 1 if text[index] == "{" else -1
                if depth == 0:
                    answers.append(text[start:index].strip())
                    break
    return answers


def natural_final(text):
    """Isolate an explicit final assertion, without using the expected answer.

    A closing discourse cue must start a paragraph. Arbitrary reasoning and
    intermediate equations are never searched for a matching gold value.
    """
    plain = text.replace("**", "").replace("__", "").replace("`", "")
    answers = list(ANSWER_CUE.finditer(plain))
    if len(answers) > 1:
        return None
    cues = answers or list(CONCLUSION_CUE.finditer(plain))
    if not cues:
        return None
    candidate = plain[cues[-1].end():].strip()
    candidate = re.split(r"\n\s*\n", candidate, maxsplit=1)[0]
    # Stop before a subsequent explanatory sentence; decimal points are retained.
    candidate = re.split(r"(?<!Mr)(?<!Ms)(?<!Mrs)(?<!Dr)[.!?](?=\s+[A-Z])", candidate, maxsplit=1)[0].strip()
    # Discard introductory context, e.g. 'after giving away 3 ..., Mary has 10'.
    candidate = re.sub(r"^(?:after|before|given|based on|using)\b[^,\n]*,\s*", "", candidate,
                       flags=re.IGNORECASE)
    return candidate or None


def final_text(text):
    if "<answer" in text or "</answer" in text:
        matches = XML.findall(text)
        if len(matches) != 1 or text.count("<answer>") != 1 or text.count("</answer>") != 1:
            return None
        return matches[0].strip()
    if "####" in text:
        return text.split("####", 1)[1].strip() if text.count("####") == 1 else None
    boxes = boxed_answers(text)
    if boxes:
        return boxes[0] if len(boxes) == 1 else None
    candidate = natural_final(text)
    if candidate:
        return candidate
    return text.strip() if len(text) <= 256 and "<reasoning>" not in text else None


def final_number(text):
    candidate = final_text(text)
    actual = number(candidate or "")
    if actual is not None:
        return actual
    # Free prose is allowed only within an explicit natural-language conclusion.
    # Malformed/duplicated canonical markers cannot fall through to this path.
    if any(marker in text for marker in ("<answer", "</answer", "####", "\\boxed", "\\fbox")):
        return None
    candidate = natural_final(text)
    if not candidate or re.search(r"\b(?:or|either|maybe|perhaps)\b", candidate, re.IGNORECASE):
        return None
    # An equation's right-hand side is its asserted result. Other multi-number
    # assertions are ambiguous and rejected rather than picking a convenient one.
    candidate = candidate.rsplit("=", 1)[-1]
    values = {number(match[0]) for match in NUMBER.finditer(candidate)}
    values.discard(None)
    return next(iter(values)) if len(values) == 1 else None


def strict_format(text):
    matched = FORMAT.fullmatch(text)
    return bool(matched and all(part.strip() for part in matched.groups())
                and all(text.count(tag) == 1 for tag in ("<reasoning>", "</reasoning>", "<answer>", "</answer>")))


def normalize_label(text, task):
    if text is None:
        return None
    text = text.strip().replace("**", "").replace("__", "").strip("$ ").rstrip(".").strip()
    if task == "boolq":
        return {"true": "true", "yes": "true", "false": "false", "no": "false"}.get(text.lower())
    matched = re.fullmatch(r"\(?([A-E])\)?", text.upper())
    return matched[1] if matched else None


def final_label(text, task):
    candidate = final_text(text)
    label = normalize_label(candidate, task)
    if label is not None:
        return label
    if any(marker in text for marker in ("<answer", "</answer", "####", "\\boxed", "\\fbox")):
        return None
    candidate = (candidate or text).replace("**", "").replace("__", "").strip()
    if task == "arc_challenge":
        candidate = re.sub(r"^(?:option|choice)\s+", "", candidate, flags=re.IGNORECASE)
    if re.search(r"\b(?:or|either|maybe|perhaps)\b", candidate, re.IGNORECASE):
        return None
    # BoolQ often opens with 'Yes, because ...'; ARC uses 'B: option text'.
    pattern = r"(true|false|yes|no)(?=[,.!:;\s]|$)" if task == "boolq" else r"\(?([A-E])\)?(?=[.:,\s]|$)"
    matched = re.match(pattern, candidate, re.IGNORECASE)
    if not matched:
        return None
    # Accept explanatory prose only after punctuation, never 'A and B'/'yes no'.
    rest = candidate[matched.end():].lstrip()
    if rest and rest[0] not in ",.!:;":
        return None
    return normalize_label(matched[1], task)


@lru_cache(maxsize=16384)
def parsed_math(text):
    from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse
    if not text or len(text) > 512:
        return ()
    latex = text if text.startswith("$") and text.endswith("$") else "$" + text + "$"
    parsed = parse(latex, extraction_config=[LatexExtractionConfig()],
                   fallback_mode="no_fallback", parsing_timeout=2)
    if not parsed:
        parsed = parse(text, extraction_config=[ExprExtractionConfig()],
                       fallback_mode="no_fallback", parsing_timeout=2)
    return tuple(parsed)


def math_correct(candidate, expected):
    """(correct, parsed) for one candidate MATH answer."""
    if candidate is None or not candidate.strip() or len(candidate) > 512:
        return False, False
    normalize = lambda value: re.sub(r"\s+", "", value).strip("$")
    if normalize(candidate) == normalize(expected):
        return True, True
    actual_number, expected_number = number(candidate), number(expected)
    if actual_number is not None and expected_number is not None:
        return actual_number == expected_number, True
    from math_verify import verify
    gold, prediction = parsed_math(expected), parsed_math(candidate)
    if not gold or not prediction:
        return False, bool(prediction)
    return bool(verify(list(gold), list(prediction), timeout_seconds=2)), True


def score_task(text, answer, correctness_weight=2.0, format_weight=0.1, task="gsm8k"):
    """Grade one completion. Wrong answers earn nothing, however well formatted."""
    if task == "gsm8k":
        actual, expected = final_number(text), number(answer)
        if expected is None:
            raise ValueError(f"Invalid GSM8K gold answer: {answer!r}")
        correct = actual is not None and actual == expected
        formatted = strict_format(text) and actual is not None
        return Score(correct, formatted, actual is not None, correctness_weight * correct,
                     format_weight * (correct and formatted))
    if task not in TASKS:
        raise ValueError(f"Unsupported task: {task}")
    candidate = final_text(text)
    if task == "math":
        correct, parsed = math_correct(candidate, answer)
    else:
        expected, actual = normalize_label(answer, task), final_label(text, task)
        if expected is None:
            raise ValueError(f"Invalid {task} gold label: {answer!r}")
        correct, parsed = actual == expected, actual is not None
    formatted = strict_format(text) and parsed
    return Score(correct, formatted, parsed, correctness_weight * correct,
                 format_weight * (correct and formatted))
