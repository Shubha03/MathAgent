from sympy import symbols, Eq, solveset, S, diff, integrate, sympify
from KnowledgeBase import search_kb
import re

def mcp_solver(query):
    x = symbols('x')
    q = query.lower()

    try:
        # Solve equations
        if "solve" in q and "=" in q:
            parts = q.split("=")
            left, right = parts[0].split("solve")[-1].strip(), parts[1].strip()
            expr = Eq(sympify(left), sympify(right))
            sol = solveset(expr, x, domain=S.Reals)
            return f"Equation: {expr}\nSolution: x = {list(sol)}"

        # Derivative
        if any(word in q for word in ["differentiate", "derivative", "d/dx"]):
            expr = re.sub(r"(differentiate|derivative|d/dx)\s+", "", q)
            d = diff(sympify(expr.replace("^", "**")), x)
            return f"d/dx({expr}) = {d}"

        # Integration
        if "integrate" in q:
            expr = q.split("integrate")[-1].strip()
            i = integrate(sympify(expr.replace("^", "**")), x)
            return f"∫({expr}) dx = {i}"

        return "Sorry, I couldn’t understand your math query."

    except Exception as e:
        return f"Error: {e}"


