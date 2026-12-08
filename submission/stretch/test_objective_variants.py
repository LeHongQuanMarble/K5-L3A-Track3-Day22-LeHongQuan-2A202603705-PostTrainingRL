import pytest

from rlvr.objectives import aggregate_loss, group_advantages
from submission.stretch.objective_variants import dr_grpo_advantages, dr_grpo_loss


def test_advantage_hand_computed():
    # rewards [1,0,0,0], G=4: trung bình 0,25. Std mẫu = sqrt((0,75^2+3*0,25^2)/3) = 0,5.
    # GRPO: 0,75/(0,5+1e-4) ~ 1,49970 và -0,25/(0,5+1e-4) ~ -0,49990.
    # Dr. GRPO: chỉ trừ trung bình -> 0,75 và -0,25.
    grpo, _ = group_advantages([1, 0, 0, 0], 4)
    dr, zero = dr_grpo_advantages([1, 0, 0, 0], 4)
    assert grpo[0] == pytest.approx(0.75 / 0.5001) and grpo[1] == pytest.approx(-0.25 / 0.5001)
    assert dr == pytest.approx([0.75, -0.25, -0.25, -0.25]) and zero == 0.0


def test_std_bias_hand_computed():
    # Cùng một cú lật một mẫu: nhóm 8 mẫu, 1 đúng. std mẫu = sqrt(0,875*0,125*8/7) ~ 0,3536.
    # GRPO khuếch đại advantage của mẫu đúng lên 0,875/0,3537 ~ 2,474; Dr. GRPO giữ 0,875.
    grpo, _ = group_advantages([1] + [0] * 7, 8)
    dr, _ = dr_grpo_advantages([1] + [0] * 7, 8)
    assert grpo[0] == pytest.approx(2.4739, abs=1e-3)
    assert dr[0] == pytest.approx(0.875)


def test_loss_hand_computed_three_ways():
    per_token, mask = [[-1], [1, 1, 1]], [[1], [1, 1, 1]]
    # GRPO: trung bình từng completion (-1 và 1) rồi trung bình = 0,0.
    # DAPO: tổng 2 / 4 token = 0,5.
    # Dr. GRPO với max_len=4: tổng 2 / (2 completion x 4) = 0,25.
    assert aggregate_loss(per_token, mask, "grpo") == 0.0
    assert aggregate_loss(per_token, mask, "dapo") == 0.5
    assert dr_grpo_loss(per_token, mask, 4) == 0.25


def test_dr_grpo_removes_length_normalisation():
    # Hai completion cùng tổng loss 2 nhưng dài 1 và 4 token. GRPO chia theo độ dài
    # nên token của completion ngắn nặng gấp 4 lần; Dr. GRPO chia cùng một hằng số.
    short, long = [[2.0]], [[0.5] * 4]
    assert aggregate_loss(short, [[1]], "grpo") == 2.0
    assert aggregate_loss(long, [[1] * 4], "grpo") == 0.5
    assert dr_grpo_loss(short, [[1]], 8) == dr_grpo_loss(long, [[1] * 4], 8) == 0.25


def test_mask_and_empty_and_bad_args():
    assert dr_grpo_loss([[5.0, 3.0]], [[1, 0]], 2) == 2.5
    assert dr_grpo_loss([], [], 4) == 0.0
    with pytest.raises(ValueError):
        dr_grpo_loss([[1.0]], [[1]], 0)
    with pytest.raises(ValueError):
        dr_grpo_loss([[1.0]], [[2]], 4)
