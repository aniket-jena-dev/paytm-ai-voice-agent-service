"""Run Meera's prompt regressions through the Pipecat text eval transport."""

import argparse
import asyncio
import os
import sys
from pathlib import Path
from socket import AF_INET, SOCK_STREAM, socket

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket
from loguru import logger
from pipecat.evals.fastapi_transport import EvalFastAPIWebsocketTransport
from pipecat.evals.scenario import EvalScenarioFile, EvalScriptScenario
from pipecat.evals.serializer import EvalSerializer, parse_eval_connect
from pipecat.evals.session import EvalSession, EvalSessionParams
from pipecat.evals.transport import EvalTransportParams
from pipecat.frames.frames import ErrorFrame, LLMRunFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat.workers.runner import WorkerRunner

from bot import campaign_context, campaign_model
from settings import Rehearsal

HERE = Path(__file__).resolve().parent
PROMPT = HERE.parents[2] / "web/public/prompts/meera-paytm-investments.md"
# Leave room for the SDK's retries within the configured Gemini free-tier quota.
TURNS_PER_BATCH = 12
LEADS: dict[str, Rehearsal] = {
    "gold": "digital_gold",
    "silver": "digital_silver",
    "funds": "mutual_funds",
    "unknown_interest": "unknown",
    "corrected_interest": "digital_gold",
    "prefers_hindi": "hindi_gold",
    "language_switch": "mutual_funds",
    "advice": "mutual_funds",
}


def eval_app(prompt: str, api_key: str, model: str, pipeline_errors: list[str]) -> FastAPI:
    app = FastAPI()

    @app.websocket("/ws")
    async def evaluate(websocket: WebSocket):
        await websocket.accept()
        flags = parse_eval_connect(await websocket.receive_json())
        if flags is None or not flags.skip_tts:
            await websocket.close(code=1008)
            return
        transport = EvalFastAPIWebsocketTransport(
            websocket, EvalTransportParams(serializer=EvalSerializer()), flags,
        )
        rehearsal = LEADS.get(websocket.query_params.get("scenario", ""))
        user, assistant = LLMContextAggregatorPair(campaign_context(rehearsal))
        llm = campaign_model(api_key, model, prompt, "en-hi", rehearsal)
        worker = PipelineWorker(Pipeline([transport.input(), user, llm, transport.output(), assistant]))
        runner = WorkerRunner(handle_sigint=False, handle_sigterm=False)
        await runner.add_workers(worker)

        @worker.event_handler("on_pipeline_error")
        async def on_error(_worker, frame: ErrorFrame):
            pipeline_errors.append(frame.error)

        @transport.event_handler("on_client_connected")
        async def on_connected(_transport, _client):
            if rehearsal:
                await worker.queue_frames([LLMRunFrame()])

        @transport.event_handler("on_client_disconnected")
        async def on_disconnected(_transport, _client):
            await worker.cancel()

        await runner.run()

    return app


async def run_cases(
    prompt: str, api_key: str, model: str, scenarios: list[EvalScriptScenario], verbose: bool,
) -> bool:
    pipeline_errors: list[str] = []
    app = eval_app(prompt, api_key, model, pipeline_errors)
    with socket(AF_INET, SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning", access_log=False))
        serve = asyncio.create_task(server.serve(sockets=[listener]))
        passed = 0
        batch_turns = 0
        try:
            while not server.started:
                if serve.done():
                    await serve
                    raise RuntimeError("Eval listener did not start.")
                await asyncio.sleep(0.02)
            for scenario in scenarios:
                name = scenario.name.rsplit("/", 1)[-1]
                retry = True
                while True:
                    if batch_turns + len(scenario.turns) > TURNS_PER_BATCH:
                        print("Waiting 60 seconds for the Gemini request quota.", flush=True)
                        await asyncio.sleep(60)
                        batch_turns = 0
                    batch_turns += len(scenario.turns)
                    pipeline_errors.clear()
                    session = EvalSession.from_scenario(
                        scenario, f"ws://127.0.0.1:{port}/ws?scenario={name}",
                        params=EvalSessionParams(default_timeout_ms=45_000),
                    )
                    result = await session.run()
                    if not pipeline_errors or not retry:
                        break
                    retry = False
                    print(f"RETRY {name} after pipeline error: {pipeline_errors[0]}", flush=True)
                    await asyncio.sleep(2)
                success = result.passed and not pipeline_errors
                passed += success
                status = "ERROR" if pipeline_errors else "PASS" if success else "FAIL"
                print(f"{status} {name} ({result.duration_ms} ms)", flush=True)
                for error in pipeline_errors:
                    print(f"  {error}", flush=True)
                for failure in result.failures:
                    print(f"  {failure.reason}", flush=True)
                if verbose or not success:
                    for event in result.events_seen:
                        print(f"  {event}", flush=True)
        finally:
            server.should_exit = True
            await serve
    print(f"{passed}/{len(scenarios)} Meera scenarios passed.")
    return passed == len(scenarios)


def main() -> int:
    logger.remove()
    logger.add(sys.stderr, level="WARNING")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", type=Path, default=PROMPT)
    parser.add_argument("--scenario", action="append", help="Run only this scenario. Repeat to select more.")
    parser.add_argument("-v", "--verbose", action="store_true", help="Print synthetic eval events.")
    args = parser.parse_args()
    suite = EvalScenarioFile.load(HERE / "evals/meera.yaml")
    scripts = {
        scenario.name.rsplit("/", 1)[-1]: scenario
        for scenario in suite.scenarios if isinstance(scenario, EvalScriptScenario)
    }
    if not scripts or (args.scenario and set(args.scenario) - scripts.keys()):
        parser.error("Select a scenario listed in evals/meera.yaml.")
    scenarios = [case for name, case in scripts.items() if not args.scenario or name in args.scenario]
    load_dotenv(HERE / ".env")
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        parser.error("Set GOOGLE_API_KEY to run the configured Gemini model.")
    model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    prompt = args.prompt.read_text(encoding="utf-8")
    return 0 if asyncio.run(run_cases(prompt, api_key, model, scenarios, args.verbose)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
