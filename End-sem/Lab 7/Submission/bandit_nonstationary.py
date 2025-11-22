import numpy as np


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


_global_bandit = NonStationaryBandit10()


def bandit_nonstat(action):
    return _global_bandit.pull(action)


if __name__ == "__main__":
    print("Testing the 10-armed non-stationary bandit...\n")

    for t in range(5):
        action = np.random.randint(1, 11)
        r = bandit_nonstat(action)
        print(f"Step {t+1}: Action={action}, Reward={r:.3f}")
