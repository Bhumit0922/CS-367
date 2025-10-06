import random
import itertools


# ------------------------------
# Evaluate fitness: number of satisfied clauses
# ------------------------------
def evaluate(solution, clauses):
    satisfied = 0
    for clause in clauses:
        ok = False
        for lit in clause:
            var = abs(lit) - 1
            if lit > 0 and solution[var]:
                ok = True
            if lit < 0 and not solution[var]:
                ok = True
        if ok:
            satisfied += 1
    return satisfied


# ------------------------------
# Hill Climbing for 3-SAT
# ------------------------------
def hill_climbing(clauses, n):
    solution = [random.choice([True, False]) for _ in range(n)]
    fitness = evaluate(solution, clauses)

    while True:
        neighbors = []
        for i in range(n):
            neighbor = solution[:]
            neighbor[i] = not neighbor[i]
            neighbors.append(neighbor)

        neighbor_fitness = [evaluate(sol, clauses) for sol in neighbors]
        best_index = max(range(len(neighbor_fitness)), key=lambda i: neighbor_fitness[i])
        best_fitness = neighbor_fitness[best_index]

        if best_fitness > fitness:
            solution = neighbors[best_index]
            fitness = best_fitness
        else:
            break

    return solution, fitness


# ------------------------------
# Beam Search for 3-SAT
# ------------------------------
def beam_search(clauses, n, w):
    beam = [[random.choice([True, False]) for _ in range(n)] for _ in range(w)]
    best_solution = max(beam, key=lambda sol: evaluate(sol, clauses))
    best_fitness = evaluate(best_solution, clauses)

    while True:
        all_neighbors = []
        for sol in beam:
            for i in range(n):
                neighbor = sol[:]
                neighbor[i] = not neighbor[i]
                all_neighbors.append(neighbor)

        scored = [(sol, evaluate(sol, clauses)) for sol in all_neighbors]
        scored.sort(key=lambda x: x[1], reverse=True)
        new_beam = [sol for sol, fit in scored[:w]]

        new_best_solution, new_best_fitness = scored[0]

        if new_best_fitness > best_fitness:
            best_solution, best_fitness = new_best_solution, new_best_fitness
            beam = new_beam
        else:
            break

    return best_solution, best_fitness


# ------------------------------
# Variable Neighborhood Descent (VND) for 3-SAT
# ------------------------------
def vnd(clauses, n, kmax):
    solution = [random.choice([True, False]) for _ in range(n)]
    fitness = evaluate(solution, clauses)

    improved = True
    while improved:
        improved = False
        k = 1
        while k <= kmax:
            neighbors = []
            for indices in itertools.combinations(range(n), k):
                neighbor = solution[:]
                for idx in indices:
                    neighbor[idx] = not neighbor[idx]
                neighbors.append(neighbor)

            neighbor_fitness = [evaluate(sol, clauses) for sol in neighbors]
            best_index = max(range(len(neighbor_fitness)), key=lambda i: neighbor_fitness[i])
            best_fitness = neighbor_fitness[best_index]

            if best_fitness > fitness:
                solution = neighbors[best_index]
                fitness = best_fitness
                improved = True
                k = 1  # restart
            else:
                k += 1
    return solution, fitness


# ------------------------------
# Main Program with User Input
# ------------------------------
if __name__ == "__main__":
    n = int(input("Enter number of variables (n): "))
    m = int(input("Enter number of clauses (m): "))

    print("Enter clauses (space-separated literals, e.g. '1 -2 3'):")
    clauses = []
    for _ in range(m):
        clause = list(map(int, input().split()))
        clauses.append(clause)

    print("\nChoose Algorithm:")
    print("1. Hill Climbing")
    print("2. Beam Search")
    print("3. Variable Neighborhood Descent (VND)")
    choice = int(input("Enter choice: "))

    if choice == 1:
        sol, fit = hill_climbing(clauses, n)
        print("\nHill Climbing Result:")
    elif choice == 2:
        w = int(input("Enter beam width w: "))
        sol, fit = beam_search(clauses, n, w)
        print("\nBeam Search Result:")
    elif choice == 3:
        kmax = int(input("Enter kmax (max neighborhood size): "))
        sol, fit = vnd(clauses, n, kmax)
        print("\nVND Result:")
    else:
        print("Invalid choice.")
        exit()

    print("Best solution:", sol)
    print("Fitness (# satisfied clauses):", fit, "/", m)
