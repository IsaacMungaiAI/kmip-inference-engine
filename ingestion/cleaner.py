import re


HEADER_PATTERNS = [
    re.compile(r"^\s*(Annual Report|Annual Financial Report|Annual Integrated Report).*$", re.IGNORECASE | re.MULTILINE),
    re.compile(r"^\s*Page\s+\d+\s*$", re.IGNORECASE | re.MULTILINE),
    re.compile(r"^\s*\d+\s*$", re.MULTILINE),
]

FOOTER_PATTERNS = [
    re.compile(r".*\d{4}\s+Annual\s+Report.*$", re.IGNORECASE),
]


def clean_text(text: str) -> str:
    for pattern in HEADER_PATTERNS:
        text = pattern.sub("", text)

    lines = text.split("\n")
    cleaned: list[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if any(p.match(stripped) for p in FOOTER_PATTERNS):
            continue
        cleaned.append(stripped)

    text = "\n".join(cleaned)
    text = re.sub(r" {2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()
