import numpy as np
import matplotlib.pyplot as plt


def hopfield_capacity_simulation(N=100, max_patterns=40, trials=5, noise_level=0.10):
    accuracy_results = []

    for P in range(1, max_patterns + 1):
        trial_accuracies = []

        for _ in range(trials):
            patterns = np.random.choice([-1, 1], (P, N))

            W = np.zeros((N, N))
            for p in patterns:
                W += np.outer(p, p)
            np.fill_diagonal(W, 0)

            original = patterns[0].copy()
            noisy = original.copy()

            n_flip = int(noise_level * N)
            indices = np.random.choice(N, n_flip, replace=False)
            noisy[indices] *= -1

            state = noisy.copy()
            for _ in range(50):
                prev = state.copy()
                for i in np.random.permutation(N):
                    activation = np.sign(W[i] @ state)
                    state[i] = 1 if activation >= 0 else -1
                if np.array_equal(prev, state):
                    break

            acc = np.mean(state == original)
            trial_accuracies.append(acc)

        accuracy_results.append(np.mean(trial_accuracies))

    return np.array(accuracy_results)


# ================= MAIN CODE =================

if __name__ == "__main__":
    N = 100
    max_patterns = 40

    print("\nRunning Hopfield Network Capacity Simulation...\n")

    results = hopfield_capacity_simulation(N=N, max_patterns=max_patterns)

    plt.figure(figsize=(7, 4))
    plt.plot(range(1, max_patterns + 1), results, marker="o")
    plt.xlabel("Number of Stored Patterns (P)")
    plt.ylabel("Recall Accuracy")
    plt.title(f"Hopfield Network Capacity Simulation (N={N})")
    plt.grid(True)
    plt.show()

    threshold = 0.90
    capacity_estimate = np.argmax(results < threshold)

    if capacity_estimate == 0:
        capacity_estimate = max_patterns

    print(f"Estimated Capacity ≈ {capacity_estimate} patterns (Accuracy > 0.90)")
