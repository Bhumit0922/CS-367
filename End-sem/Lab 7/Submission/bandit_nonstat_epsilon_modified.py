import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass

np.random.seed(42)


class NonStationaryBandit10:
    def __init__(self, init_mean=0.0, sigma_walk=0.01):
        self.means = np.ones(10) * init_mean
        self.sigma_walk = sigma_walk

    def step_random_walk(self):
        self.means += np.random.normal(0, self.sigma_walk, 10)

    def pull(self, action):
        a = action - 1
        reward = np.random.normal(self.means[a], 1.0)
        self.step_random_walk()
        return reward

    def current_best(self):
        return int(np.argmax(self.means)) + 1


@dataclass
class EpsilonGreedySampleAverage:
    epsilon: float = 0.1
    k: int = 10

    def reset(self):
        self.Q = np.zeros(self.k)
        self.N = np.zeros(self.k, dtype=int)

    def select_action(self):
        if np.random.rand() < self.epsilon:
            return np.random.randint(1, self.k + 1)
        else:
            return int(np.argmax(self.Q) + 1)

    def update(self, action, reward):
        a = action - 1
        self.N[a] += 1
        self.Q[a] += (reward - self.Q[a]) / self.N[a]


@dataclass
class EpsilonGreedyConstantStep:
    epsilon: float = 0.1
    alpha: float = 0.1
    k: int = 10

    def reset(self):
        self.Q = np.zeros(self.k)

    def select_action(self):
        if np.random.rand() < self.epsilon:
            return np.random.randint(1, self.k + 1)
        else:
            return int(np.argmax(self.Q) + 1)

    def update(self, action, reward):
        a = action - 1
        self.Q[a] += self.alpha * (reward - self.Q[a])


def run_experiment(runs=200, time_steps=10000, epsilon=0.1, alpha=0.1):
    k = 10
    avg_rewards_sa = np.zeros(time_steps)
    opt_action_frac_sa = np.zeros(time_steps)

    avg_rewards_const = np.zeros(time_steps)
    opt_action_frac_const = np.zeros(time_steps)

    for run in range(runs):
        bandit_sa = NonStationaryBandit10()
        bandit_const = NonStationaryBandit10()
        agent_sa = EpsilonGreedySampleAverage(epsilon=epsilon, k=k)
        agent_const = EpsilonGreedyConstantStep(epsilon=epsilon, alpha=alpha, k=k)
        agent_sa.reset()
        agent_const.reset()

        rewards_sa = np.zeros(time_steps)
        rewards_const = np.zeros(time_steps)
        opt_sa = np.zeros(time_steps, dtype=int)
        opt_const = np.zeros(time_steps, dtype=int)

        for t in range(time_steps):
            true_best_sa = bandit_sa.current_best()
            a_sa = agent_sa.select_action()
            r_sa = bandit_sa.pull(a_sa)
            agent_sa.update(a_sa, r_sa)
            rewards_sa[t] = r_sa
            if a_sa == true_best_sa:
                opt_sa[t] = 1

            true_best_const = bandit_const.current_best()
            a_const = agent_const.select_action()
            r_const = bandit_const.pull(a_const)
            agent_const.update(a_const, r_const)
            rewards_const[t] = r_const
            if a_const == true_best_const:
                opt_const[t] = 1

        avg_rewards_sa += rewards_sa
        avg_rewards_const += rewards_const
        opt_action_frac_sa += opt_sa
        opt_action_frac_const += opt_const

        if (run + 1) % max(1, runs // 5) == 0:
            print(f"Completed runs: {run+1}/{runs}")

    avg_rewards_sa /= runs
    avg_rewards_const /= runs
    opt_action_frac_sa /= runs
    opt_action_frac_const /= runs

    return (
        avg_rewards_sa,
        opt_action_frac_sa,
        avg_rewards_const,
        opt_action_frac_const,
    )


runs = 200
time_steps = 10000
epsilon = 0.1
alpha = 0.1

avg_rewards_sa, opt_frac_sa, avg_rewards_const, opt_frac_const = run_experiment(
    runs=runs, time_steps=time_steps, epsilon=epsilon, alpha=alpha
)


def smooth(x, window=50):
    return np.convolve(x, np.ones(window) / window, mode="same")


plt.figure(figsize=(8, 4))
plt.plot(smooth(avg_rewards_sa), label="Sample-average ε-greedy")
plt.plot(smooth(avg_rewards_const), label=f"Const-α ε-greedy (α={alpha})")
plt.xlabel("Time step")
plt.ylabel("Average reward (smoothed)")
plt.title("Average Reward over Time (non-stationary 10-armed bandit)")
plt.legend()
plt.grid(True)
plt.show()

plt.figure(figsize=(8, 4))
plt.plot(smooth(opt_frac_sa, window=50) * 100, label="Sample-average ε-greedy")
plt.plot(smooth(opt_frac_const, window=50) * 100, label=f"Const-α ε-greedy (α={alpha})")
plt.xlabel("Time step")
plt.ylabel("% Optimal Action (smoothed)")
plt.title("Percent Optimal Action over Time (non-stationary bandit)")
plt.legend()
plt.grid(True)
plt.show()

print("\nFinal average reward (last 100 steps):")
print("Sample-average:", np.mean(avg_rewards_sa[-100:]))
print("Const-alpha  :", np.mean(avg_rewards_const[-100:]))

print("\nFinal % optimal action (last 100 steps):")
print("Sample-average:", 100 * np.mean(opt_frac_sa[-100:]))
print("Const-alpha  :", 100 * np.mean(opt_frac_const[-100:]))
