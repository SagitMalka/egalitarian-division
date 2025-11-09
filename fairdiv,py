import cvxpy as cp
import numpy as np

def egalitarian_fractional(matrix):
    """
    Examples
    --------
    >>> import io, contextlib
    >>> f = io.StringIO()
    >>> with contextlib.redirect_stdout(f):
    ...     alloc, utils = egalitarian_fractional([[81,19,1],[70,1,29]])
    >>> bool(round(utils[0],3) == round(utils[1],3))
    True
    >>> bool(0.50 < alloc[0,0] < 0.60)
    True
    >>> bool(0.40 < alloc[1,0] < 0.50)
    True
    """

    V = np.array(matrix, dtype=float)
    n, m = V.shape

    x = cp.Variable((n, m), nonneg=True)
    utilities = cp.sum(cp.multiply(V, x), axis=1)
    t = cp.Variable()

    constraints = [cp.sum(x[:, j]) == 1 for j in range(m)]
    constraints += [utilities[i] >= t for i in range(n)]
    constraints += [x <= 1]

    problem = cp.Problem(cp.Maximize(t), constraints)
    problem.solve()

    allocation = x.value
    util_values = utilities.value

    print("Egalitarian Fractional Allocation:")
    for i in range(n):
        for j in range(m):
            print(f"Agent {i} gets {allocation[i,j]:.3f} of resource {j}")
        print(f"Utility of Agent {i}: {util_values[i]:.3f}")
        print()

    return allocation, util_values

def leximin_fractional(matrix):
    """
    Examples
    --------
    >>> import io, contextlib
    >>> f = io.StringIO()
    >>> with contextlib.redirect_stdout(f):
    ...     alloc, utils = leximin_fractional([[81,19,1],[70,1,29]])
    >>> bool(abs(utils[0] - utils[1]) < 1e-3)
    True
    """

    V = np.array(matrix, dtype=float)
    n, m = V.shape

    x = cp.Variable((n, m), nonneg=True)
    utilities = cp.sum(cp.multiply(V, x), axis=1)

    base_constraints = [cp.sum(x[:, j]) == 1 for j in range(m)]
    base_constraints += [x <= 1]

    fixed_constraints = []
    remaining = list(range(n))

    for _ in range(n):
        t = cp.Variable()
        prob = cp.Problem(cp.Maximize(t),
                          base_constraints + fixed_constraints +
                          [utilities[i] >= t for i in remaining])
        prob.solve()

        uvals = utilities.value
        min_u = min(uvals[i] for i in remaining)
        tight = [i for i in remaining if abs(uvals[i] - min_u) < 1e-6]

        for i in tight:
            fixed_constraints.append(utilities[i] >= min_u)

        remaining = [i for i in remaining if i not in tight]
        if not remaining:
            break

    final = cp.Problem(cp.Maximize(0), base_constraints + fixed_constraints)
    final.solve()

    allocation = x.value
    util_values = utilities.value

    print("Leximin Fractional Allocation:")
    for i in range(n):
        for j in range(m):
            print(f"Agent {i} gets {allocation[i,j]:.3f} of resource {j}")
        print(f"Utility of Agent {i}: {util_values[i]:.3f}")
        print()

    return allocation, util_values
