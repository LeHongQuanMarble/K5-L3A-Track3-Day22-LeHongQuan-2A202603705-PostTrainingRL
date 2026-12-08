"""S4: biến thể objective Dr. GRPO (Liu et al., 2025) so với GRPO và DAPO.

Dr. GRPO bỏ hai thiên lệch của GRPO:
  1. không chia advantage cho std của nhóm (std nhỏ làm bài quá dễ hoặc quá khó bị khuếch đại);
  2. không chia loss từng completion cho độ dài của nó, mà chia mọi completion cho cùng
     một hằng số (max_len), nên completion dài không bị chia nhỏ gradient theo từng token.
"""

from rlvr.objectives import aggregate_loss, group_advantages


def dr_grpo_advantages(rewards, G):
    """Chỉ trừ trung bình nhóm (scale='none')."""
    return group_advantages(rewards, G, scale="none")


def dr_grpo_loss(per_token, mask, max_len):
    """Tổng loss token được giữ chia cho (số completion x max_len)."""
    if isinstance(max_len, bool) or not isinstance(max_len, int) or max_len <= 0:
        raise ValueError("max_len phải là int dương")
    if not per_token:
        return 0.0
    aggregate_loss(per_token, mask, "dapo")  # tái dùng để kiểm hình dạng, kiểu và mask
    total = sum(v for losses, flags in zip(per_token, mask) for v, f in zip(losses, flags) if f)
    return total / (len(per_token) * max_len)
