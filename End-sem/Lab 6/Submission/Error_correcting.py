import numpy as np
import matplotlib.pyplot as plt


def hopfield_error_correction(N=100, P=3, trials=5, noise_levels=None):
    if noise_levels is None:
        noise_levels = np.linspace(0, 0.6, 13)

    results = []

    for noise in noise_levels:
        accs = []

        for _ in range(trials):
            patterns = np.random.choice([-1, 1], (P, N))

            W = np.zeros((N, N))
            for p in patterns:
                W += np.outer(p, p)
            np.fill_diagonal(W, 0)

            original = patterns[0].copy()
            noisy = original.copy()

            n_flip = int(noise * N)
            idx = np.random.choice(N, n_flip, replace=False)
            noisy[idx] *= -1

            state = noisy.copy()
            for _ in range(50):
                prev = state.copy()
                for i in np.random.permutation(N):
                    activation = np.sign(W[i] @ state)
                    state[i] = 1 if activation >= 0 else -1
                if np.array_equal(prev, state):
                    break

            acc = np.mean(state == original)
            accs.append(acc)

        results.append(np.mean(accs))

    return noise_levels, np.array(results)


noise_levels, accuracies = hopfield_error_correction(N=100, P=3, trials=5)

plt.figure(figsize=(7, 4))
plt.plot(noise_levels * 100, accuracies, marker="o")
plt.xlabel("Noise level (percentage of flipped bits)")
plt.ylabel("Recall accuracy")
plt.title("Error-Correcting Capability of Hopfield Network (N=100)")
plt.grid(True)
plt.show()

accuracies
