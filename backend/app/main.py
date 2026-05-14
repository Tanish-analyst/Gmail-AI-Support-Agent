# app/main.py

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from rag import rag_chain, retriever

app = FastAPI(title="Mamaearth FAQ RAG")

class AskRequest(BaseModel):
    question: str

@app.get("/")
def root():
    return {"status": "ok"}

@app.post("/ask")
def ask(req: AskRequest):

    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Empty question")

    answer = rag_chain.invoke(req.question)

    docs = retriever.invoke(req.question)

    sources = [
        {
            "content": d.page_content,
            "metadata": d.metadata
        }
        for d in docs
    ]

    return {
        "answer": answer,
        "sources": sources
    }