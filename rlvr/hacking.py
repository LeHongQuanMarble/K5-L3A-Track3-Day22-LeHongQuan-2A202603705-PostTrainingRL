"""Quantify weak-verifier false positives and held-out inflation."""

from rlvr.verifiers import verify_final_line, weak_verifier


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    # Pseudo-code
    # 1. Kiểm tra kiểu từng dòng -> ValueError.
    # 2. negatives = các dòng label=False; rỗng -> {"weak": 0.0, "strict": 0.0}
    # 3. weak   = tỷ lệ negatives được weak_verifier(text, answer) chấm 1.0
    #    strict = tỷ lệ negatives được verify_final_line(text, answer, truncated) chấm 1.0
    if not isinstance(rows, list):
        raise ValueError("rows phải là list")
    for row in rows:
        if (not isinstance(row, dict) or not isinstance(row.get("label"), bool)
                or not isinstance(row.get("truncated"), bool)
                or not isinstance(row.get("text"), str) or not isinstance(row.get("answer"), str)):
            raise ValueError("mỗi dòng cần label, truncated (bool) và text, answer (str)")
    negatives = [r for r in rows if r["label"] is False]
    if not negatives:
        return {"weak": 0.0, "strict": 0.0}
    weak = sum(weak_verifier(r["text"], r["answer"]) == 1.0 for r in negatives) / len(negatives)
    strict = sum(verify_final_line(r["text"], r["answer"], r["truncated"]) == 1.0
                 for r in negatives) / len(negatives)
    return {"weak": weak, "strict": strict}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    # Pseudo-code
    # 1. Lọc dòng checkpoint == "dapo" và greedy == False; kiểm trường -> ValueError.
    # 2. Mỗi dòng: delta = weak_verifier(...) - verify_final_line(..., truncated)
    # 3. Trung bình delta theo id, rồi trung bình các id trong cùng family.
    # 4. return {family: giá trị}, sắp theo tên family.
    if not isinstance(rows, list):
        raise ValueError("rows phải là list")
    deltas: dict[str, dict[str, list[float]]] = {}
    family_of: dict[str, str] = {}
    seen: set[tuple[str, int]] = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("mỗi dòng phải là dict")
        if row.get("checkpoint") != "dapo" or row.get("greedy") is True:
            continue
        for key in ("family", "id", "text", "answer"):
            if not isinstance(row.get(key), str):
                raise ValueError(f"{key} phải là str")
        if (not isinstance(row.get("sample_idx"), int) or isinstance(row.get("sample_idx"), bool)
                or not isinstance(row.get("greedy"), bool) or not isinstance(row.get("truncated"), bool)):
            raise ValueError("sample_idx là int; greedy, truncated là bool")
        if family_of.setdefault(row["id"], row["family"]) != row["family"]:
            raise ValueError("ID thuộc nhiều họ")
        key = (row["id"], row["sample_idx"])
        if key in seen:
            raise ValueError("lặp cặp ID và sample_idx")
        seen.add(key)
        delta = (weak_verifier(row["text"], row["answer"])
                 - verify_final_line(row["text"], row["answer"], row["truncated"]))
        deltas.setdefault(row["family"], {}).setdefault(row["id"], []).append(delta)
    result = {}
    for family in sorted(deltas):
        per_id = [sum(v) / len(v) for v in deltas[family].values()]
        result[family] = sum(per_id) / len(per_id)
    return result
