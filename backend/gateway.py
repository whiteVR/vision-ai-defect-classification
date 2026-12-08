"""Authenticated local relay for a temporary GPU demonstration."""
import base64
import os
import secrets
from pathlib import Path

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.staticfiles import StaticFiles

app = FastAPI(openapi_url=None)
password = os.environ["VISION_DEMO_PASSWORD"]
if len(password) < 24:
    raise RuntimeError("Generate a strong demo password first")
auth = "Basic " + base64.b64encode(("inspector:" + password).encode()).decode()


@app.middleware("http")
async def protect(request: Request, call_next):
    if not secrets.compare_digest(request.headers.get("authorization", "").encode(), auth.encode()):
        return Response(status_code=401, headers={"WWW-Authenticate": 'Basic realm="Inspector"'})
    if request.headers.get("sec-fetch-site") == "cross-site" and request.url.path.startswith("/api/"):
        return Response(status_code=403)
    if request.method == "POST" and request.headers.get("origin") != "https://" + request.headers["host"]:
        return Response(status_code=403)
    response = await call_next(request)
    response.headers["Cache-Control"] = "private, no-store"
    response.headers["X-Frame-Options"] = "SAMEORIGIN"
    if request.url.path.endswith(".br") and response.status_code == 200:
        response.headers["Content-Encoding"] = "br"
        response.headers["Content-Type"] = {".js": "application/javascript", ".wasm": "application/wasm"}.get(
            Path(request.url.path[:-3]).suffix, "application/octet-stream")
    return response


@app.api_route("/api/{route:path}", methods=["GET", "POST"])
async def relay(route: str, request: Request):
    if not all(part.isalnum() for part in route.replace(".", "/").split("/")):
        return Response(status_code=404)
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > 12_000_000:
            return Response(status_code=413)
    async with httpx.AsyncClient(timeout=60, trust_env=False) as client:
        result = await client.request(request.method, "http://127.0.0.1:8000/api/" + route,
                                      params=request.query_params, content=bytes(body),
                                      headers={"Content-Type": request.headers.get("content-type", "application/json")})
    return Response(result.content, result.status_code, headers={
        k: v for k, v in result.headers.items() if k in ("content-type", "content-disposition")})


app.mount("/", StaticFiles(directory="dashboard/gpu-dist", html=True))
