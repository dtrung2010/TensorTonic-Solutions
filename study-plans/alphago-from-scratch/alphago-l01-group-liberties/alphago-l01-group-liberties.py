import numpy as np
from collections import deque

def go_group_liberties(board: list, row: int, col: int) -> tuple:
    """
    Find the same-colour group connected to (row, col) and its liberties.

    Returns:
        (group_coords, liberty_coords)
        - group_coords: list of [r, c], sorted by row then col
        - liberty_coords: list of [r, c], sorted by row then col
    """
    b = np.asarray(board)
    n = b.shape[0]
    color = b[row, col]

    # BFS để tìm nhóm
    visited = np.zeros((n, n), dtype=bool)
    group = []
    liberties = set()

    q = deque([(row, col)])
    visited[row, col] = True

    while q:
        r, c = q.popleft()
        group.append([r, c])

        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if not (0 <= nr < n and 0 <= nc < n):
                continue

            if b[nr, nc] == 0:
                # Ô trống kề cạnh → liberty
                liberties.add((nr, nc))
            elif b[nr, nc] == color and not visited[nr, nc]:
                # Cùng màu và chưa thăm → vào nhóm
                visited[nr, nc] = True
                q.append((nr, nc))

    # Sắp xếp theo (row, col)
    group.sort()
    liberty_list = sorted([list(p) for p in liberties])

    return group, liberty_list