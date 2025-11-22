import numpy as np

N = 10
A, B, C = 500, 500, 200
dt = 0.01
steps = 3000

np.random.seed(2)
coords = np.random.rand(N, 2)

D = np.sqrt(((coords[:, None, :] - coords[None, :, :]) ** 2).sum(axis=2))
np.fill_diagonal(D, 0)

x = 0.5 * np.ones((N, N)) + 0.1 * np.random.randn(N, N)


def energy(x):
    e1 = A / 2 * np.sum((np.sum(x, axis=1) - 1) ** 2)
    e2 = B / 2 * np.sum((np.sum(x, axis=0) - 1) ** 2)
    e3 = 0
    for i in range(N):
        for j in range(N):
            if i != j:
                for t in range(N):
                    e3 += D[i, j] * x[i, t] * x[j, (t + 1) % N]
    return e1 + e2 + C * e3


for step in range(steps):
    grad = np.zeros_like(x)

    grad += A * (np.sum(x, axis=1) - 1)[:, None]
    grad += B * (np.sum(x, axis=0) - 1)[None, :]

    for i in range(N):
        for j in range(N):
            if i != j:
                for t in range(N):
                    grad[i, t] += C * D[i, j] * x[j, (t + 1) % N]

    x = x - dt * grad
    x = np.clip(x, 0, 1)

tour = np.argmax(x, axis=0)

print("=== FINAL TSP ROUTE ===")
print(tour)

total_length = sum(D[tour[t], tour[(t + 1) % N]] for t in range(N))
print("Tour length:", total_length)

print("\nCity coordinates:")
print(coords)
