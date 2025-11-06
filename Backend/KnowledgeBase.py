from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import json

DATA = [
    # Basic Arithmetic Operations
    {"question": "Add 5 and 3", "solution": "5 + 3 = 8"},
    {"question": "What is 12 plus 8", "solution": "12 + 8 = 20"},
    {"question": "Subtract 7 from 15", "solution": "15 - 7 = 8"},
    {"question": "What is 25 minus 9", "solution": "25 - 9 = 16"},
    {"question": "Multiply 6 and 7", "solution": "6 × 7 = 42"},
    {"question": "Find product of 8 and 9", "solution": "8 × 9 = 72"},
    {"question": "Divide 56 by 8", "solution": "56 ÷ 8 = 7"},
    {"question": "What is 45 divided by 9", "solution": "45 ÷ 9 = 5"},
    {"question": "What is 2 squared", "solution": "2² = 4"},
    {"question": "Find cube of 3", "solution": "3³ = 27"},
    {"question": "What is square root of 49", "solution": "√49 = 7"},
    {"question": "What is 10 percent of 200", "solution": "(10/100) × 200 = 20"},
    {"question": "Convert 1/4 to decimal", "solution": "1/4 = 0.25"},
    {"question": "Simplify 5 + 2 × 3", "solution": "2 × 3 = 6 ⇒ 5 + 6 = 11"},
    {"question": "What is 15 mod 4", "solution": "15 mod 4 = 3"},
    {"question": "Find the average of 4, 8, and 12", "solution": "(4 + 8 + 12)/3 = 24/3 = 8"},

    # Algebra
    {"question": "Solve for x: x^2 - 5x + 6 = 0", "solution": "x = 2 or x = 3"},
    {"question": "Solve for x: 3x + 7 = 16", "solution": "3x = 9 ⇒ x = 3"},
    {"question": "Find the value of x if 2^(x+1) = 16", "solution": "2^(x+1) = 2^4 ⇒ x + 1 = 4 ⇒ x = 3"},
    {"question": "Find the roots of x^2 + 4x + 4 = 0", "solution": "(x + 2)^2 = 0 ⇒ x = -2 (double root)"},
    {"question": "If a + b = 7 and ab = 10, find a^2 + b^2", "solution": "(a + b)^2 - 2ab = 49 - 20 = 29"},

    # Calculus
    {"question": "Differentiate sin(x) + cos(x)", "solution": "d/dx(sin x + cos x) = cos x - sin x"},
    {"question": "Differentiate e^(2x)", "solution": "d/dx(e^(2x)) = 2e^(2x)"},
    {"question": "Integrate x^2 dx", "solution": "∫x^2 dx = (x^3)/3 + C"},
    {"question": "Integrate sin(x) dx", "solution": "∫sin(x) dx = -cos(x) + C"},
    {"question": "Find the derivative of ln(x^2 + 1)", "solution": "d/dx ln(x^2 + 1) = (2x)/(x^2 + 1)"},
    {"question": "Find ∫(2x + 3) dx", "solution": "x^2 + 3x + C"},

    # Coordinate Geometry
    {"question": "Find the slope of the line passing through (1,2) and (3,8)", "solution": "Slope = (8 - 2)/(3 - 1) = 6/2 = 3"},
    {"question": "Find the equation of a line with slope 2 passing through (0,3)", "solution": "y - 3 = 2(x - 0) ⇒ y = 2x + 3"},
    {"question": "Find the distance between (1,2) and (4,6)", "solution": "√((4-1)² + (6-2)²) = √(9 + 16) = 5"},
    {"question": "Find the coordinates of the midpoint between (2,3) and (4,7)", "solution": "((2+4)/2, (3+7)/2) = (3,5)"},
    {"question": "Find the equation of the circle with center (0,0) and radius 5", "solution": "x² + y² = 25"},

    # Trigonometry
    {"question": "Find sin(30°)", "solution": "sin(30°) = 1/2"},
    {"question": "Find cos(60°)", "solution": "cos(60°) = 1/2"},
    {"question": "Find tan(45°)", "solution": "tan(45°) = 1"},
    {"question": "Find the value of sin^2(45°) + cos^2(45°)", "solution": "sin²θ + cos²θ = 1"},
    {"question": "Simplify sin(90° - θ)", "solution": "sin(90° - θ) = cos(θ)"},

    # Vectors
    {"question": "Find the magnitude of vector a = 3i + 4j", "solution": "|a| = √(3² + 4²) = 5"},
    {"question": "Find the dot product of i + j and i - j", "solution": "(i + j)·(i - j) = 1*1 + 1*(-1) = 0"},
    {"question": "Find the angle between vectors i and j", "solution": "cos θ = (i·j)/(|i||j|) = 0 ⇒ θ = 90°"},
    {"question": "Find unit vector of 2i + 2j + 1k", "solution": "|v| = √(2² + 2² + 1²) = 3 ⇒ unit vector = (2i + 2j + k)/3"},

    # Matrices & Determinants
    {"question": "Find determinant of [[1,2],[3,4]]", "solution": "1*4 - 2*3 = -2"},
    {"question": "If A = [[2,0],[0,2]], find A^2", "solution": "A² = [[4,0],[0,4]]"},
    {"question": "Find the inverse of [[1,2],[3,4]]", "solution": "A⁻¹ = (1/(1*4 - 2*3)) * [[4,-2],[-3,1]] = (-1/2)*[[4,-2],[-3,1]]"},

    # Probability & Statistics
    {"question": "Find probability of getting a head in a coin toss", "solution": "1/2"},
    {"question": "Find probability of getting a sum of 7 when two dice are rolled", "solution": "Favorable outcomes = 6 ⇒ P = 6/36 = 1/6"},
    {"question": "If mean = 10 and sum of values = 50, find number of observations", "solution": "mean = sum/n ⇒ 10 = 50/n ⇒ n = 5"},

    # Physics-math style
    {"question": "Find acceleration if v = 10 m/s, u = 0, t = 5 s", "solution": "a = (v - u)/t = (10 - 0)/5 = 2 m/s²"},
    {"question": "Find displacement if u = 5 m/s, a = 2 m/s², t = 3 s", "solution": "s = ut + ½at² = 5*3 + 0.5*2*9 = 15 + 9 = 24 m"}
]



vectorizer = TfidfVectorizer()
corpus = [d["question"] for d in DATA]
vectors = vectorizer.fit_transform(corpus)

def search_kb(query):
    q_vec = vectorizer.transform([query])
    sim = cosine_similarity(q_vec, vectors).flatten()
    idx = sim.argmax()
    if sim[idx] > 0.75:
        return DATA[idx]["solution"]
    return None
   