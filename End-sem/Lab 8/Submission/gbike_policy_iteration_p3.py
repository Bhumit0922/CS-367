import math
import numpy as np
from pprint import pprint

MAX_BIKES = 20
MAX_MOVE = 5
RENTAL_REWARD = 10
MOVE_COST_PER_BIKE = 2
FREE_SHUTTLE = 1
PARKING_SURCHARGE_COST = 4
PARKING_THRESHOLD = 10
GAMMA = 0.9

REQ_MEAN_1 = 3
REQ_MEAN_2 = 4
RET_MEAN_1 = 3
RET_MEAN_2 = 2

POISSON_UPPER = 11


def poisson_pmf(n, lam):
    return math.exp(-lam) * (lam**n) / math.factorial(n)


def build_poisson_probs(lam, upper=POISSON_UPPER):
    probs = [poisson_pmf(n, lam) for n in range(upper)]
    tail = 1.0 - sum(probs)
    probs.append(tail)
    return probs


req_probs_1 = build_poisson_probs(REQ_MEAN_1)
req_probs_2 = build_poisson_probs(REQ_MEAN_2)
ret_probs_1 = build_poisson_probs(RET_MEAN_1)
ret_probs_2 = build_poisson_probs(RET_MEAN_2)
POISSON_BINS = len(req_probs_1)

ACTIONS = np.arange(-MAX_MOVE, MAX_MOVE + 1)


def valid_actions_for_state(n1, n2):
    acts = []
    for a in ACTIONS:
        if a > 0:
            if a <= n1 and (n2 + a) <= MAX_BIKES:
                acts.append(a)
        elif a < 0:
            move = -a
            if move <= n2 and (n1 + move) <= MAX_BIKES:
                acts.append(a)
        else:
            acts.append(0)
    return acts


def movement_cost(action):
    if action > 0:
        move_paid = max(0, action - FREE_SHUTTLE)
        return MOVE_COST_PER_BIKE * move_paid
    else:
        return MOVE_COST_PER_BIKE * abs(action)


def parking_surcharge(n1_after_move, n2_after_move):
    cost = 0
    if n1_after_move > PARKING_THRESHOLD:
        cost += PARKING_SURCHARGE_COST
    if n2_after_move > PARKING_THRESHOLD:
        cost += PARKING_SURCHARGE_COST
    return cost


def expected_return(state, action, V):
    n1, n2 = state
    n1_after = n1 - action
    n2_after = n2 + action
    n1_after = max(0, min(MAX_BIKES, n1_after))
    n2_after = max(0, min(MAX_BIKES, n2_after))

    move_cost = movement_cost(action)
    park_cost = parking_surcharge(n1_after, n2_after)

    exp_return = -move_cost - park_cost

    for req1 in range(POISSON_BINS):
        p_req1 = req_probs_1[req1]
        for req2 in range(POISSON_BINS):
            p_req2 = req_probs_2[req2]
            prob_req = p_req1 * p_req2

            real_req1 = req1 if req1 < POISSON_UPPER else POISSON_UPPER
            real_req2 = req2 if req2 < POISSON_UPPER else POISSON_UPPER

            rent1 = min(n1_after, real_req1)
            rent2 = min(n2_after, real_req2)
            reward = (rent1 + rent2) * RENTAL_REWARD

            b1_after_rent = n1_after - rent1
            b2_after_rent = n2_after - rent2

            for ret1 in range(POISSON_BINS):
                p_ret1 = ret_probs_1[ret1]
                for ret2 in range(POISSON_BINS):
                    p_ret2 = ret_probs_2[ret2]
                    prob = prob_req * p_ret1 * p_ret2

                    real_ret1 = ret1 if ret1 < POISSON_UPPER else POISSON_UPPER
                    real_ret2 = ret2 if ret2 < POISSON_UPPER else POISSON_UPPER

                    n1_next = min(b1_after_rent + real_ret1, MAX_BIKES)
                    n2_next = min(b2_after_rent + real_ret2, MAX_BIKES)

                    exp_return += prob * (reward + GAMMA * V[n1_next, n2_next])

    return exp_return


def policy_iteration(max_iter=1000, eval_theta=1e-3, eval_iter_cap=1000):
    policy = np.zeros((MAX_BIKES + 1, MAX_BIKES + 1), dtype=int)
    V = np.zeros((MAX_BIKES + 1, MAX_BIKES + 1))
    it = 0
    while True:
        it += 1
        for _ in range(eval_iter_cap):
            delta = 0
            for n1 in range(MAX_BIKES + 1):
                for n2 in range(MAX_BIKES + 1):
                    old = V[n1, n2]
                    a = policy[n1, n2]
                    V[n1, n2] = expected_return((n1, n2), a, V)
                    delta = max(delta, abs(old - V[n1, n2]))
            if delta < eval_theta:
                break
        policy_stable = True
        for n1 in range(MAX_BIKES + 1):
            for n2 in range(MAX_BIKES + 1):
                old_action = policy[n1, n2]
                best_a = old_action
                best_val = -1e12
                for a in valid_actions_for_state(n1, n2):
                    val = expected_return((n1, n2), a, V)
                    if val > best_val:
                        best_val = val
                        best_a = a
                policy[n1, n2] = best_a
                if best_a != old_action:
                    policy_stable = False
        print(f"[P3] Iter {it} stable? {policy_stable}")
        if policy_stable or it >= max_iter:
            break
    return policy, V


if __name__ == "__main__":
    print("Running policy iteration for Gbike Problem 3 (modified) ...")
    policy, V = policy_iteration()
    print("Done.\nOptimal policy (moves from loc1 -> loc2):")
    pprint(policy)
    print("\nValue function (V[n1,n2]):")
    np.set_printoptions(precision=1, suppress=True)
    print(V)
