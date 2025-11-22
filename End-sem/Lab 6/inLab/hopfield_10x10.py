import numpy as np
import matplotlib.pyplot as plt


class HopfieldNetwork:
    def __init__(self, n):
        self.n = n
        self.W = np.zeros((n, n), dtype=float)

    @staticmethod
    def to_bipolar(pattern):
        return np.where(np.array(pattern) == 0, -1, 1)

    @staticmethod
    def from_bipolar(pattern):
        return np.where(np.array(pattern) <= 0, 0, 1)

    def train_hebb(self, patterns):
        self.W = np.zeros((self.n, self.n))
        for p in patterns:
            p = np.array(p).flatten()
            if set(np.unique(p)) <= {0, 1}:
                p = HopfieldNetwork.to_bipolar(p)
            self.W += np.outer(p, p)
        np.fill_diagonal(self.W, 0)

    def update(self, state, synchronous=False, steps=50):
        s = np.array(state).flatten()
        if set(np.unique(s)) <= {0, 1}:
            s = HopfieldNetwork.to_bipolar(s)

        for _ in range(steps):
            prev = s.copy()
            if synchronous:
                s = np.where(self.W @ s >= 0, 1, -1)
            else:
                for i in np.random.permutation(self.n):
                    s[i] = 1 if (self.W[i] @ s) >= 0 else -1

            if np.array_equal(prev, s):
                break

        return s


# ===================== UTILITIES ======================


def show_pattern(vec, title=""):
    arr = np.array(vec).reshape(10, 10)
    plt.imshow(arr, cmap="gray_r")
    plt.title(title)
    plt.axis("off")
    plt.show()


def flatten(p):
    return np.array(p).reshape(-1)


def corrupt(pattern, noise):
    """Flip 'noise' fraction of bits"""
    p = np.array(pattern).copy().flatten()
    n = int(noise * p.size)
    idx = np.random.choice(p.size, n, replace=False)
    p[idx] = 1 - p[idx]
    return p


# ===================== MAIN EXAMPLE ======================

if __name__ == "__main__":
    A = np.zeros((10, 10), dtype=int)
    np.fill_diagonal(A, 1)

    B = np.zeros((10, 10), dtype=int)
    B[4:6, :] = 1
    B[:, 4:6] = 1

    C = np.zeros((10, 10), dtype=int)
    C[0, :] = C[-1, :] = 1
    C[:, 0] = C[:, -1] = 1

    patterns = [flatten(A), flatten(B), flatten(C)]

    net = HopfieldNetwork(100)
    net.train_hebb(patterns)

    print("Training complete.")

    for i, pat in enumerate(patterns):
        noisy = corrupt(pat, 0.3)
        show_pattern(noisy.reshape(10, 10), f"Pattern {i+1} (Noisy)")

        recalled = net.update(noisy, synchronous=False, steps=100)
        recalled = HopfieldNetwork.from_bipolar(recalled)

        show_pattern(recalled.reshape(10, 10), f"Recalled Pattern {i+1}")
