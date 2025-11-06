import json
from KnowledgeBase import DATA

def record_feedback(query, solution, rating):
    fb = {"query": query, "solution": solution, "rating": rating}
    with open("feedback.json", "a") as f:
        json.dump(fb, f)
        f.write("\n")
    if rating >= 4:
        DATA.append({"question": query, "solution": solution})