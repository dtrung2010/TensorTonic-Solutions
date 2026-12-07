import numpy as np

def pad_sequences(seqs: list, pad_value: int = 0, max_len: int | None = None) -> np.ndarray:
    """
    Returns: np.ndarray of shape (N, L) where:
      N = len(seqs)
      L = max_len if provided else max(len(seq) for seq in seqs) or 0

    Post-padding + post-truncation.
    """
    # 1. Xử lý danh sách rỗng
    if len(seqs) == 0:
        return np.empty((0, 0), dtype=np.int64)

    # 2. Xác định độ dài mục tiêu L
    if max_len is None:
        L = max(len(seq) for seq in seqs)
    else:
        L = max_len

    # 3. Khởi tạo mảng đầu ra chứa đầy pad_value
    N = len(seqs)
    out = np.full((N, L), pad_value, dtype=np.int64)

    # 4. Với mỗi chuỗi: cắt nếu dài, điền nếu ngắn
    for i, seq in enumerate(seqs):
        # Chỉ lấy tối đa L phần tử đầu (post-truncation)
        take = seq[:L]
        out[i, :len(take)] = take

    return out