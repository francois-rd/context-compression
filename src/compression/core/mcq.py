AnswerLabel = str
AnswerTerm = str


def clean_up_special(s: str, special: str = ".^$*+?{}[]()\\") -> str:
    return "".join(["\\" * (c in special) + c for c in s])
