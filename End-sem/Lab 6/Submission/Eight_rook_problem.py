import numpy as np

N = 8
neurons = N * N

A = 5
B = 5


def index(i, j):
    return i * N + j


def build_weight_matrix():
    W = np.zeros((neurons, neurons))

    for i in range(N):
        for j in range(N):
            for k in range(N):
                if j != k:
                    W[index(i, j)][index(i, k)] += -2 * A

                if i != k:
                    W[index(i, j)][index(k, j)] += -2 * B

    np.fill_diagonal(W, 0)
    return W


def energy(x, W):
    return -0.5 * x.T @ W @ x


def hopfield_update(x, W, steps=200):
    for _ in range(steps):
        prev = x.copy()
        for i in np.random.permutation(len(x)):
            raw = W[i] @ x
            x[i] = 1 if raw >= 0 else 0
        if np.array_equal(prev, x):
            break
    return x


# ===================== MAIN =====================

if __name__ == "__main__":
    W = build_weight_matrix()

    x = np.random.randint(0, 2, neurons)

    print("Initial Energy:", energy(x, W))

    x_final = hopfield_update(x, W)
    print("Final Energy:", energy(x_final, W))

    board = x_final.reshape((8, 8))
    print("\nSolution Board (1 = rook):\n")
    print(board)
