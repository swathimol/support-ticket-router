import logging
import os
import secrets
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import joblib
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, StringConstraints

from .router import route

log = logging.getLogger("ticketrouter")
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=5000)]

class Ticket(BaseModel):
    text: Text

class Batch(BaseModel):
    tickets: list[Text] = Field(min_length=1, max_length=100)

@asynccontextmanager
async def lifespan(app: FastAPI):
    # joblib uses pickle: load only model files you trained yourself
    app.state.bundle = joblib.load(os.getenv("MODEL_PATH", "models/baseline.joblib"))
    yield

app = FastAPI(title="Support Ticket Router", version="1.0.0", lifespan=lifespan)

def auth(x_api_key: str | None = Header(default=None)):
    key = os.getenv("API_KEY")
    if key and not secrets.compare_digest((x_api_key or "").encode(), key.encode()):
        raise HTTPException(401, "Invalid or missing X-API-Key")

@app.get("/", include_in_schema=False)
def demo():
    return FileResponse(Path(__file__).parent / "static" / "index.html")

@app.get("/health")
def health(request: Request):
    return {"status": "ok", "backend": request.app.state.bundle["backend"]}

@app.post("/v1/tickets/route", dependencies=[Depends(auth)])
def route_one(ticket: Ticket, request: Request):
    result = route(request.app.state.bundle, [ticket.text])[0]
    log.info("routed queue=%s escalate=%s", result["queue"], result["escalate"])  # no ticket text in logs
    return result

@app.post("/v1/tickets/batch", dependencies=[Depends(auth)])
def route_batch(batch: Batch, request: Request):
    return {"results": route(request.app.state.bundle, batch.tickets)}
