import random

def generate_kSAT(k: int, m: int, n: int):
    clauses = []
    variables = list(range(1, n + 1))

    for _ in range(m):
        clause = set()
        while len(clause) < k:
            var = random.choice(variables)
            negate = random.choice([True, False])
            lit = -var if negate else var

            # Prevent x and ¬x in same clause
            if -lit in clause:
                continue
            clause.add(lit)
        clauses.append(list(clause))

    return clauses



def pretty_print(formula):
    """Print CNF formula in standard SAT notation."""
    result = []
    for clause in formula:
        literals = []
        for lit in clause:
            if lit > 0:
                literals.append(f"x{lit}")
            else:
                literals.append(f"¬x{-lit}")
        result.append("(" + " ∨ ".join(literals) + ")")
    print(" ∧ ".join(result))


# -------------------
# Main with user input
# -------------------
if __name__ == "__main__":
    k = int(input("Enter k (literals per clause): "))
    m = int(input("Enter m (number of clauses): "))
    n = int(input("Enter n (number of variables): "))

    formula = generate_kSAT(k, m, n)

    print("\nGenerated Random k-SAT formula (list form):")
    for clause in formula:
        print(clause)

    print("\nGenerated Random k-SAT formula (CNF form):")
    pretty_print(formula)
