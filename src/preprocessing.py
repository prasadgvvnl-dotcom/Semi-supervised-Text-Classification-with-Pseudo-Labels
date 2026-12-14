"""Text preprocessing shared by the training notebook and the Flask app.

Every parameter comes from config.json, so training and serving apply identical cleaning.
"""
import html
import re

_APOSTROPHE = re.compile(r"\s?&?#39;")          
_NUM_ENTITY = re.compile(r"&?#(\d{1,4});")
_NAMED_ENTITY = re.compile(r"&?\b(quot|amp|lt|gt|apos|nbsp);")
_NAMED = {"quot": '"', "amp": "&", "lt": "<", "gt": ">", "apos": "'", "nbsp": " "}
_TAG = re.compile(r"<[^<>]{0,60}>")
_WS = re.compile(r"\s+")


def _numeric_entity(match):
    n = int(match.group(1))
    try:
        return bytes([n]).decode("cp1252") if n < 256 else chr(n)
    except (UnicodeDecodeError, ValueError):
        return " "


def build_source_pattern(source_tags):
    """Regex that removes '(Reuters)'-style tags and 'Reuters - ' prefixes for the given tag list."""
    if not source_tags:
        return None
    alt = "|".join(re.escape(t) for t in sorted(source_tags, key=len, reverse=True))
    return re.compile(rf"\(\s*(?:{alt})\s*\)|(?:(?<=\s)|^)(?:{alt})\s+-\s+")


def clean_text(text, source_pattern=None):
    """Fix encoding artefacts, strip HTML tags and backslashes, optionally strip source tags, normalise spaces."""
    if text is None:
        return ""
    text = str(text)
    text = _APOSTROPHE.sub("'", text)
    text = _NUM_ENTITY.sub(_numeric_entity, text)
    text = _NAMED_ENTITY.sub(lambda m: _NAMED[m.group(1)], text)
    text = html.unescape(text)
    text = _TAG.sub(" ", text)
    text = text.replace("\\", " ")
    if source_pattern is not None:
        text = source_pattern.sub(" ", text)
    return _WS.sub(" ", text).strip()


class Preprocessor:
    """Callable cleaner configured from config.json; also validates user input for the app."""

    def __init__(self, config):
        self.min_words = int(config.get("min_words", 3))
        self.pattern = build_source_pattern(config.get("source_tags", []))

    def __call__(self, text):
        return clean_text(text, self.pattern)

    def validate(self, text):
        """Return (ok, message). Used by the app to reject empty or too-short input instead of crashing."""
        if text is None or not str(text).strip():
            return False, "Please enter a news headline or article."
        if len(self.__call__(text).split()) < self.min_words:
            return False, f"Please enter at least {self.min_words} words so the topic can be judged."
        return True, ""
