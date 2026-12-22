"""Check that even a skewed mesh fits the CUDA ray traversal stack."""
import numpy as np

from nablaengine.sensors.robot_mesh import LEAF, bvh


def main():
    # Exponential spacing makes SAH peel off a few distant triangles at a time.
    tris = np.zeros((201, 3, 3), np.float32)
    tris[:, :, 0] = np.exp2(np.arange(-100, 101))[:, None]
    tris[:, 1, 1] = tris[:, 2, 2] = 1
    _, nodes, order = bvh(tris)
    pending = [(0, 0)]
    seen = []
    while pending:
        node, depth = pending.pop()
        assert depth <= 31, depth
        left, right = nodes[node]
        if left < 0:
            assert 0 < right <= LEAF
            start = -left - 1
            seen.extend(order[start:start + right])
        else:
            pending.extend([(left, depth + 1), (right, depth + 1)])
    assert sorted(seen) == list(range(len(tris)))


if __name__ == "__main__":
    main()
