from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from guardrails import validate_input, sanitize_output
from RouterNode import route_query
from SelfLearning import record_feedback

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class Question(BaseModel):
    question: str

class Feedback(BaseModel):
    question: str
    solution: str
    rating: int


@app.post("/solve")
async def solve_math(q: Question):
    try:
        validate_input(q.question)
        result = route_query(q.question)
        safe_output = sanitize_output(result)
        return {"solution": safe_output}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/feedback")
async def feedback(data: Feedback):
    try:
        record_feedback(data.question, data.solution, data.rating)
        return {"message": "Feedback recorded successfully"}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
