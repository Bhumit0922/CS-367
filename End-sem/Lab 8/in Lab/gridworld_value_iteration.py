import numpy as np

ROWS, COLS = 3, 4

grid = np.array([[0, 0, 0, 2], [0, 1, 0, 3], [0, 0, 0, 0]])

terminals = {2: 1.0, 3: -1.0}

ACTIONS = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}

slip = {"U": ["L", "R"], "D": ["L", "R"], "L": ["U", "D"], "R": ["U", "D"]}


def inb(r, c):
    return 0 <= r < ROWS and 0 <= c < COLS


def step(r, c, act):
    dr, dc = ACTIONS[act]
    nr, nc = r + dr, c + dc
    if not inb(nr, nc) or grid[nr, nc] == 1:
        return r, c
    return nr, nc


def value_iteration(reward_nonterm, gamma=0.99, theta=1e-4):
    V = np.zeros((ROWS, COLS))
    while True:
        Vnew = V.copy()
        for r in range(ROWS):
            for c in range(COLS):
                if grid[r, c] in terminals:
                    Vnew[r, c] = terminals[grid[r, c]]
                    continue
                best = -1e9
                for a in ACTIONS:
                    val = 0
                    nr, nc = step(r, c, a)
                    rew = terminals.get(grid[nr, nc], reward_nonterm)
                    val += 0.8 * (
                        rew + (0 if grid[nr, nc] in terminals else gamma * V[nr, nc])
                    )
                    for s in slip[a]:
                        nr, nc = step(r, c, s)
                        rew = terminals.get(grid[nr, nc], reward_nonterm)
                        val += 0.1 * (
                            rew
                            + (0 if grid[nr, nc] in terminals else gamma * V[nr, nc])
                        )
                    best = max(best, val)
                Vnew[r, c] = best
        if np.max(np.abs(Vnew - V)) < theta:
            return Vnew
        V = Vnew


rewards = [-2, 0.1, 0.02, 1]
for r in rewards:
    print(f"\nValue Function for r(s)={r}:\n")
    print(value_iteration(r))
