"""Split tasks and calibrate offline group sampling."""

import ast
import json
import math

from rlvr.prompting import prompt_hash


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _check_passrates(passrates) -> dict:
    if not isinstance(passrates, list):
        raise ValueError("passrates phải là list")
    seen = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("mỗi dòng phải là dict")
        for key in ("id", "family"):
            if not isinstance(row.get(key), str) or not row[key]:
                raise ValueError(f"{key} phải là str khác rỗng")
        if not _is_int(row.get("c")) or not 0 <= row["c"] <= 8:
            raise ValueError("c phải là int trong [0, 8]")
        if "n" in row and (not _is_int(row["n"]) or row["n"] != 8):
            raise ValueError("n, nếu có, phải bằng 8")
        if row["id"] in seen:
            raise ValueError(f"id lặp: {row['id']}")
        seen[row["id"]] = row
    return seen


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    # Pseudo-code
    # 1. Kiểm tra kiểu: không phải str -> TypeError.
    # 2. Parse expr thành cây (tự viết parser, hoặc dùng ast.parse(mode="eval") rồi
    #    chỉ cho phép: số nguyên, dấu trừ một ngôi trước số, +, -, *). Sai -> ValueError.
    # 3. canonical(node):
    #        lá số   -> str(int(giá trị))
    #        nút op  -> left, right = canonical(con trái), canonical(con phải)
    #                   nếu op là + hoặc *: sắp (left, right) theo thứ tự từ điển
    #                   trả "(" + left + op + right + ")"
    # 4. return canonical(gốc)
    if not isinstance(expr, str):
        raise TypeError("expr phải là str")
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except (SyntaxError, ValueError) as error:
        raise ValueError(f"biểu thức sai cú pháp: {expr!r}") from error

    def canonical(node) -> str:
        if isinstance(node, ast.Constant):
            if type(node.value) is int:
                return str(node.value)
            raise ValueError("literal không phải số nguyên")
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            operand = node.operand
            if isinstance(operand, ast.Constant) and type(operand.value) is int:
                return str(-operand.value)
            raise ValueError("dấu âm chỉ được đứng liền trước literal")
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult)):
            left, right = canonical(node.left), canonical(node.right)
            op = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*"}[type(node.op)]
            if op in "+*" and right < left:
                left, right = right, left
            return "(" + left + op + right + ")"
        raise ValueError("toán tử ngoài miền")

    return canonical(tree.body)


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    # Pseudo-code
    # 1. Kiểm tra từng dòng (id, family, expr, prompt, split) -> ValueError nếu sai.
    # 2. Duyệt rows theo id tăng dần (quy tắc tie-break khi trùng id: xem docstring).
    # 3. Giữ ba tập đã thấy: id, prompt_hash(prompt) (import từ rlvr.prompting),
    #    expr_fingerprint(expr). Trùng bất kỳ tập nào -> bỏ dòng.
    # 4. split = "heldout" nếu family thuộc heldout_families, ngược lại dùng split
    #    gốc (phải là train_pool hoặc dev).
    # 5. return {"train_pool": [...], "dev": [...], "heldout": [...]}
    if not isinstance(rows, list) or not isinstance(heldout_families, (tuple, list)):
        raise ValueError("rows phải là list và heldout_families là tuple")
    valid_splits = ("train_pool", "dev", "heldout")
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("mỗi dòng phải là dict")
        for key in ("id", "family"):
            if not isinstance(row.get(key), str) or not row[key]:
                raise ValueError(f"{key} phải là str khác rỗng")
        if not isinstance(row.get("expr"), str):
            raise ValueError("expr phải là str")
        prompt = row.get("prompt")
        if not isinstance(prompt, list) or not all(isinstance(m, dict) for m in prompt):
            raise ValueError("prompt phải là list message")
        if row.get("split") not in valid_splits:
            raise ValueError("split phải thuộc train_pool, dev, heldout")
        expr_fingerprint(row["expr"])
    rank = {"heldout": 0, "dev": 1, "train_pool": 2}

    def canon(row):
        return json.dumps(row, ensure_ascii=False, sort_keys=True)

    ordered = sorted(rows, key=lambda r: (r["id"], rank[r["split"]], canon(r)))
    out = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids, seen_prompts, seen_prints = set(), set(), set()
    heldout = set(heldout_families)
    for row in ordered:
        digest = prompt_hash(row["prompt"])
        fingerprint = expr_fingerprint(row["expr"])
        if row["id"] in seen_ids or digest in seen_prompts or fingerprint in seen_prints:
            continue
        seen_ids.add(row["id"])
        seen_prompts.add(digest)
        seen_prints.add(fingerprint)
        out["heldout" if row["family"] in heldout else row["split"]].append(row)
    return out


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    # Pseudo-code
    # 1. Kiểm tra miền của p và G -> ValueError.
    # 2. return P(cả G mẫu đúng) + P(cả G mẫu sai)
    for value in (p, G):
        if isinstance(value, bool):
            raise ValueError("không nhận bool")
    if not isinstance(p, (int, float)) or not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("p phải nằm trong [0, 1]")
    if not isinstance(G, int) or G < 1:
        raise ValueError("G phải là int >= 1")
    if G == 1 or p in (0, 1):
        return 1.0
    return float(p ** G + (1 - p) ** G)


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    # Pseudo-code
    # 1. Kiểm tra miền tham số và từng dòng -> ValueError.
    # 2. eligible = các dòng có lo <= c <= hi, sắp theo (abs(c - 4), id).
    #    Ít hơn n dòng -> ValueError.
    # 3. Nếu per_family=False: lấy n id đầu của eligible.
    # 4. Ngược lại: gom eligible theo family; mỗi vòng duyệt family theo tên,
    #    lấy id kế tiếp của family đó (bỏ family đã hết), đến khi đủ n.
    _check_passrates(passrates)
    if not _is_int(n) or n < 0 or not _is_int(lo) or not _is_int(hi) or not 0 <= lo <= hi <= 8:
        raise ValueError("n, lo, hi ngoài miền")
    if not isinstance(per_family, bool):
        raise ValueError("per_family phải là bool")
    eligible = sorted((r for r in passrates if lo <= r["c"] <= hi),
                      key=lambda r: (abs(r["c"] - 4), r["id"]))
    if len(eligible) < n:
        raise ValueError("không đủ ID đủ điều kiện")
    if n == 0:
        return []
    if not per_family:
        return [r["id"] for r in eligible[:n]]
    by_family: dict[str, list[str]] = {}
    for r in eligible:
        by_family.setdefault(r["family"], []).append(r["id"])
    queues = [by_family[name] for name in sorted(by_family)]
    picked: list[str] = []
    depth = 0
    while len(picked) < n:
        for queue in queues:
            if depth < len(queue):
                picked.append(queue[depth])
                if len(picked) == n:
                    break
        depth += 1
    return picked


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    # Pseudo-code
    # 1. Tạo dict id -> c, kiểm id thiếu hoặc lặp -> ValueError.
    # 2. Với mỗi id trong ids: p = c / 8, tính zero_std_prob(p, G).
    # 3. return trung bình (ids rỗng -> 0.0)
    by_id = _check_passrates(passrates)
    if not isinstance(ids, list) or len(set(ids)) != len(ids):
        raise ValueError("ids phải là list không lặp")
    if any(i not in by_id for i in ids):
        raise ValueError("ID thiếu trong passrates")
    if not ids:
        return 0.0
    return sum(zero_std_prob(by_id[i]["c"] / 8, G) for i in ids) / len(ids)
