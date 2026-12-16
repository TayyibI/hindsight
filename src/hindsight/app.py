"""Local demo: ``uvicorn hindsight.app:app`` then open http://127.0.0.1:8000"""
from __future__ import annotations

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from . import service
from .data import ROOT

app = FastAPI(title="Hindsight")


class CompileIn(BaseModel):
    sentence: str
    hotel: str = "sim"


class ReplayIn(BaseModel):
    rule: dict
    hotel: str = "sim"


class DrillRealIn(BaseModel):
    rule: dict
    stay_day: int
    run_day: int


class DrillIn(BaseModel):
    stay_day: int
    run_day: int


@app.get("/", response_class=HTMLResponse)
def index():
    body = (ROOT / "web" / "index.html").read_text()
    return ("<!doctype html><html lang='en'><head><meta charset='utf-8'>"
            "<meta name='viewport' content='width=device-width, initial-scale=1, viewport-fit=cover'>"
            "<style>[hidden]{display:none!important}body{margin:0}</style></head><body>" + body + "</body></html>")


@app.post("/api/compile")
def compile_(x: CompileIn):
    return service.compile_flow(x.sentence, x.hotel)


@app.post("/api/replay")
def replay_(x: ReplayIn):
    return service.replay_flow(x.rule, x.hotel)


@app.post("/api/drill")
def drill_(x: DrillIn):
    return service.drill(x.stay_day, x.run_day)


@app.post("/api/drill_real")
def drill_real(x: DrillRealIn):
    return service.drill_real(x.rule, x.stay_day, x.run_day)
