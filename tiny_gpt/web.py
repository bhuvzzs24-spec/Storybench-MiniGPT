"""Local two-checkpoint story comparison API."""

import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from time import perf_counter

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .finetune import continuation_instruction, prompt_ids
from .generate import generate, load_inference
from .tokenizer import EOS

ROOT = Path(__file__).resolve().parents[1]
LOG = logging.getLogger(__name__)
MODELS = {"pretrained": "fiction-v1", "fine_tuned": "fiction-sft-v1"}


class GenerationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True, allow_inf_nan=False)

    prompt: str = Field(min_length=1, max_length=2500)
    temperature: float = Field(default=0.85, ge=0, le=2)
    top_k: int = Field(default=40, ge=0, le=4096)
    top_p: float = Field(default=0.9, gt=0, le=1)
    max_new_tokens: int = Field(default=64, ge=1, le=256)

    @field_validator("prompt")
    @classmethod
    def valid_unicode(cls, prompt: str) -> str:
        prompt.encode("utf-8")
        return prompt


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def model_info(runs, models):
    pretrain = runs / MODELS["pretrained"]
    sft = runs / MODELS["fine_tuned"]
    training = read_json(pretrain / "summary.json")
    evaluation = read_json(pretrain / "evaluation" / "results.json")
    supervised = read_json(sft / "results.json")
    model = models["pretrained"][0]
    return {
        "architecture": {
            "parameters": sum(p.numel() for p in model.parameters()),
            "layers": model.config.num_layers, "heads": model.config.num_heads,
            "context_tokens": model.config.context_length, "vocabulary": model.config.vocab_size,
        },
        "pretraining": {
            "processed_tokens": training["processed_tokens"],
            "checkpoint_step": training["best_step"],
        },
        "test_evaluation": {
            "targets": evaluation["test_targets"],
            **evaluation["models"]["Pretrained GPT"],
        },
        "instruction_validation": {
            "training_examples": supervised["examples"]["train"],
            "validation_examples": supervised["examples"]["validation"],
            "pretrained": supervised["pretrained_validation"],
            "fine_tuned": supervised["best_fine_tuned_validation"],
        },
    }


def create_app(runs: Path = ROOT / "runs") -> FastAPI:
    generation_lock = Lock()

    @asynccontextmanager
    async def lifespan(app):
        torch.set_num_threads(4)
        models = {
            key: load_inference(runs / folder / "best.pt", runs / folder / "tokenizer.json")
            for key, folder in MODELS.items()
        }
        app.state.models = models
        app.state.info = model_info(runs, models)
        yield

    app = FastAPI(title="Storybench", lifespan=lifespan, docs_url=None, redoc_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])

    @app.middleware("http")
    async def browser_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["Content-Security-Policy"] = (
            "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
            "img-src 'self' data:; base-uri 'none'; frame-ancestors 'none'; form-action 'self'"
        )
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, error: RequestValidationError):
        details = [{key: issue[key] for key in ("loc", "msg", "type")} for issue in error.errors()]
        return JSONResponse({"detail": details}, status_code=422)

    @app.get("/api/models")
    def get_models(request: Request):
        return request.app.state.info

    @app.post("/api/generate")
    def compare(settings: GenerationRequest, request: Request):
        origin = request.headers.get("origin")
        if origin and origin != f"{request.url.scheme}://{request.url.netloc}":
            raise HTTPException(status_code=403, detail="Generate from the local Storybench page.")
        results = {}
        with generation_lock:
            for name, (model, tokenizer) in request.app.state.models.items():
                try:
                    ids = prompt_ids(tokenizer, continuation_instruction(settings.prompt))
                    greedy = settings.temperature == 0
                    start = perf_counter()
                    continuation = generate(
                        model, ids, max_new_tokens=settings.max_new_tokens,
                        eos_id=tokenizer.token_to_id(EOS), temperature=settings.temperature,
                        top_k=None if greedy or settings.top_k == 0 else settings.top_k,
                        top_p=None if greedy else settings.top_p, seed=42,
                    )
                    elapsed = perf_counter() - start
                    results[name] = {
                        "text": tokenizer.decode(continuation),
                        "latency_ms": elapsed * 1000,
                        "token_count": len(continuation),
                        "tokens_per_second": len(continuation) / elapsed,
                        "stop_reason": "eos" if len(continuation) < settings.max_new_tokens else "limit",
                        "prompt_truncated": len(ids) > model.config.context_length,
                    }
                except (RuntimeError, ValueError) as error:
                    LOG.exception("Generation failed for %s", name)
                    raise HTTPException(status_code=500, detail="Generation failed. Try a shorter prompt or token limit.") from error
        return {"outputs": results}

    app.mount("/", StaticFiles(directory=ROOT / "tiny_gpt" / "web_assets", html=True), name="web")
    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8765)
