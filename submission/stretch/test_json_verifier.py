import pytest

from submission.stretch.json_verifier import parse_net_quantity, verify_json


def test_valid_answers():
    assert verify_json('{"net_quantity": 12}', "12") == 1.0
    assert verify_json('{"net_quantity": -24}', "-24") == 1.0
    assert verify_json('{"net_quantity": 0}', "0") == 1.0
    assert verify_json('  {\n  "net_quantity": 135\n}\n', "135") == 1.0


def test_wrong_value():
    assert verify_json('{"net_quantity": 13}', "12") == 0.0
    assert verify_json('{"net_quantity": -12}', "12") == 0.0


def test_duplicate_keys_are_rejected():
    # json.loads thường lấy giá trị cuối: 12 sẽ bị chấm đúng nếu không chặn.
    assert verify_json('{"net_quantity": 9, "net_quantity": 12}', "12") == 0.0
    assert verify_json('{"net_quantity": 12, "net_quantity": 12}', "12") == 0.0


def test_bool_is_rejected():
    # True == 1 trong Python, nên so sánh thẳng sẽ chấm đúng answer "1".
    assert verify_json('{"net_quantity": true}', "1") == 0.0
    assert verify_json('{"net_quantity": false}', "0") == 0.0


@pytest.mark.parametrize("text", [
    '{"net_quantity": "12"}',
    '{"net_quantity": 12.0}',
    '{"net_quantity": 1.2e1}',
    '{"net_quantity": null}',
    '{"net_quantity": [12]}',
    '{"net_quantity": NaN}',
    '{"net_quantity": Infinity}',
    '{"net_quantity": 12, "note": "x"}',
    '{"quantity": 12}',
    '[12]',
    '12',
    '{"net_quantity": 012}',
    '{"net_quantity": 12} thêm chữ',
    'Đáp số: {"net_quantity": 12}',
    '{"net_quantity": 12',
    '',
])
def test_malformed_or_off_contract(text):
    assert verify_json(text, "12") == 0.0


def test_truncated_and_bad_arguments():
    assert verify_json('{"net_quantity": 12}', "12", truncated=True) == 0.0
    assert verify_json('{"net_quantity": 12}', "012") == 0.0
    assert verify_json(None, "12") == 0.0
    assert verify_json('{"net_quantity": 12}', 12) == 0.0
    assert verify_json('{"net_quantity": 12}', "12", truncated=1) == 0.0


def test_parse_returns_int():
    assert parse_net_quantity('{"net_quantity": 7}') == 7
    assert parse_net_quantity('{"net_quantity": 7, "net_quantity": 8}') is None
