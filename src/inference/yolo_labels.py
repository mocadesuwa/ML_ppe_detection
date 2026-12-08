"""Normalize YOLO class IDs and names for prediction."""
import re


def class_names(names: object) -> dict[int, str]:
    message = "Model class names must have distinct non-empty names and contiguous integer IDs"
    if not isinstance(names, (dict, list)) or not names:
        raise ValueError(message)
    normalized = {}
    for key, name in (enumerate(names) if isinstance(names, list) else names.items()):
        numeric_string = isinstance(key, str) and re.fullmatch(r"[0-9]+", key)
        if isinstance(key, bool) or not (isinstance(key, int) or numeric_string):
            raise ValueError(message)
        index = int(key)
        if index in normalized or not isinstance(name, str) or not name.strip():
            raise ValueError(message)
        normalized[index] = name
    if sorted(normalized) != list(range(len(normalized))) or len(set(normalized.values())) != len(normalized):
        raise ValueError(message)
    return normalized
