import re

_whitespace_re = re.compile(r"\s+")
_noise_re = re.compile(r"[^\S\r\n]+")

def clean_text(t: str) -> str:
    """
    Light normalization for OCR noise without destroying meaning:
    - lowercase
    - collapse whitespace
    - strip
    """
    if not t:
        return ""
    t = t.lower()
    t = _whitespace_re.sub(" ", t)        # collapse whitespace
    t = t.strip()
    return t
