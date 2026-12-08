"""S3: verifier cho đầu ra JSON có trường net_quantity.

Hợp đồng: text là đúng một object JSON, có đúng khóa net_quantity với giá trị là
số nguyên JSON (không phải bool, không phải số thực, không phải chuỗi) và bằng answer.
Chặn khóa trùng (JSON chuẩn cho phép, nhưng Python lấy giá trị cuối nên dễ bị lừa),
bool (True == 1 trong Python), NaN/Infinity, và completion bị cắt.
"""

import json
import re

_CANON_INT = re.compile(r"(?:0|-?[1-9][0-9]*)", re.ASCII)
FIELD = "net_quantity"


class _Rejected(ValueError):
    pass


def _no_duplicates(pairs):
    keys = [key for key, _ in pairs]
    if len(keys) != len(set(keys)):
        raise _Rejected("khóa trùng")
    return dict(pairs)


def _reject_constant(name):
    raise _Rejected(f"hằng không hợp lệ: {name}")


def parse_net_quantity(text):
    """Trả int nếu text đúng hợp đồng, ngược lại None."""
    if not isinstance(text, str):
        return None
    try:
        data = json.loads(text, object_pairs_hook=_no_duplicates, parse_constant=_reject_constant)
    except (ValueError, RecursionError):
        return None
    if not isinstance(data, dict) or set(data) != {FIELD}:
        return None
    value = data[FIELD]
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def verify_json(text, answer, truncated=False):
    """1.0 khi JSON đúng hợp đồng, giá trị bằng answer (chuỗi nguyên chuẩn) và không bị cắt."""
    if not isinstance(text, str) or not isinstance(answer, str) or not isinstance(truncated, bool):
        return 0.0
    if truncated or _CANON_INT.fullmatch(answer) is None:
        return 0.0
    value = parse_net_quantity(text)
    return 1.0 if value is not None and str(value) == answer else 0.0
