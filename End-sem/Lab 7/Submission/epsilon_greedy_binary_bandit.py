import numpy as np
import matplotlib.pyplot as plt


class BinaryBandit:
    def __init__(self, p1, p2):
        self.p = [p1, p2]

    def pull(self, action):
        return 1 if np.random.rand() < self.p[action - 1] else 0


def epsilon_greedy(bandit, episodes=5000, epsilon=0.1):
    Q = [0.0, 0.0]
    N = [0, 0]

    rewards = []
    actions = []

    for t in range(1, episodes + 1):

        if np.random.rand() < epsilon:
            action = np.random.randint(1, 3)
        else:
            action = 1 + np.argmax(Q)

        reward = bandit.pull(action)

        a = action - 1
        N[a] += 1
        Q[a] += (reward - Q[a]) / N[a]

        rewards.append(reward)
        actions.append(action)

    return Q, rewards, actions


if __name__ == "__main__":

    banditA = BinaryBandit(p1=0.7, p2=0.4)

    Q, rewards, actions = epsilon_greedy(banditA, episodes=5000, epsilon=0.1)

    print("Estimated Value Q1:", Q[0])
    print("Estimated Value Q2:", Q[1])
    print("Best action learned:", 1 + np.argmax(Q))

    cumulative = np.cumsum(rewards) / np.arange(1, len(rewards) + 1)

    plt.figure(figsize=(6, 4))
    plt.plot(cumulative)
    plt.title("Average Reward Over Time (ε = 0.1)")
    plt.xlabel("Episode")
    plt.ylabel("Average Reward")
    plt.grid(True)
    plt.show()

    plt.figure(figsize=(6, 4))
    plt.plot(actions)
    plt.title("Actions Chosen Over Time")
    plt.xlabel("Episode")
    plt.ylabel("Action")
    plt.yticks([1, 2])
    plt.grid(True)
    plt.show()
