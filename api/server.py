import os
import sys
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from core.inference import LlamaInference
from agents.controller import RecursiveLAM
from memory.vector_db import MemoryLayer

app = FastAPI(title="AetherMind-Sovereign API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class InferenceRequest(BaseModel):
    goal: str
    max_steps: int = 8

class DocumentIngest(BaseModel):
    title: str
    content: str
    year: int
    credibility: float

llm = LlamaInference()
mem = MemoryLayer()

@app.get("/")
def read_root():
    return {"status": "ok", "message": "AetherMind-Sovereign API running"}

@app.post("/api/reason")
def reason_goal(req: InferenceRequest):
    try:
        agent = RecursiveLAM(llm, max_steps=req.max_steps)
        final = agent.run(req.goal)
        
        # We'll just return a simplified JSON payload for the frontend
        return {
            "success": True,
            "goal": req.goal,
            "steps_taken": final.current_step,
            "latency_ms": final.elapsed_ms(),
            "confidence": final.synthesis_report.confidence_score if final.synthesis_report else 0,
            "report_title": final.synthesis_report.title if final.synthesis_report else "",
            "report_summary": final.synthesis_report.summary if final.synthesis_report else "",
            "history": [
                {
                    "action": h.action_type.value,
                    "query": h.query,
                    "rationale": h.rationale
                } for h in final.history
            ]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/health")
def get_health():
    return mem.health()

@app.post("/api/ingest")
def ingest_doc(doc: DocumentIngest):
    added = mem.add_documents(
        docs=[doc.content],
        metadatas=[{"source": doc.title, "year": doc.year, "credibility": doc.credibility}]
    )
    return {"added": added}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
