"""PAI v1 browser test signaling and lifecycle callbacks."""

import asyncio
import hashlib
import hmac
import json
import os
import re
import secrets
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from time import monotonic, time
from typing import Literal, TypeVar
from uuid import UUID, uuid4

import aiohttp
import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from loguru import logger
from pipecat.transports.smallwebrtc.connection import IceServer, SmallWebRTCConnection
from pydantic import BaseModel, ValidationError

from bot import run_bot
from outbox import Outbox
from recordings import CallCapture, open_recording, recording_key, upload_recording
from settings import (
    CARTESIA_VOICES,
    DEEPGRAM_VOICES,
    GOOGLE_VOICES,
    LANGUAGES,
    MAX_AGENT_REQUEST_BYTES,
    Offer,
    Provision,
    Settings,
)

TOKEN_SECONDS = 120
CONNECT_SECONDS = 30
MEDIA_SECONDS = 600
RETAIN_SECONDS = 900
MAX_ACTIVE = 4
MAX_SESSIONS = 100
PEER_CLOSE_SECONDS = 4
EventKind = Literal["connected", "completed", "failed", "cancelled", "artifacts"]
CLOUDFLARE_TLS_TURN = "turns:turn.cloudflare.com:443?transport=tcp"


def timestamp(now: datetime | None = None) -> str:
    return (now or datetime.now(UTC)).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def signed_headers(secret: str, body: bytes, stamp: str) -> dict[str, str]:
    signed = stamp.encode() + b"." + body
    digest = hmac.new(secret.encode(), signed, hashlib.sha256).hexdigest()
    return {
        "content-type": "application/json",
        "x-pai-timestamp": stamp,
        "x-pai-signature": "sha256=" + digest,
    }


def has_token(request: Request, expected: str) -> bool:
    value = request.headers.get("authorization", "").encode()
    return secrets.compare_digest(value, ("Bearer " + expected).encode())


async def disconnect_peer(peer: SmallWebRTCConnection):
    try:
        async with asyncio.timeout(PEER_CLOSE_SECONDS):
            await peer.disconnect()
    except Exception as error:
        logger.warning("Peer cleanup failed ({})", type(error).__name__)


Payload = TypeVar("Payload", bound=BaseModel)


async def read_payload(request: Request, model: type[Payload], max_size: int) -> Payload:
    data = bytearray()
    async for chunk in request.stream():
        data.extend(chunk)
        if len(data) > max_size:
            raise HTTPException(413, "Request body too large")
    try:
        return model.model_validate_json(bytes(data))
    except ValidationError as error:
        raise HTTPException(422, "Invalid voice request") from error


@dataclass
class Session:
    provision: Provision = field(repr=False)
    token: str = field(default_factory=lambda: secrets.token_urlsafe(32), repr=False)
    expires_at: datetime = field(
        default_factory=lambda: datetime.now(UTC) + timedelta(seconds=TOKEN_SECONDS),
    )
    deadline: float = field(default_factory=lambda: monotonic() + TOKEN_SECONDS)
    stop: asyncio.Event = field(default_factory=asyncio.Event)
    offered: bool = False
    started: float | None = None
    terminal: bool = False
    delivery: asyncio.Task | None = None
    relay: asyncio.Task[IceServer] | None = field(default=None, repr=False)


@dataclass(frozen=True, slots=True)
class EndedSession:
    deadline: float
    token_digest: bytes = field(repr=False)

    def matches(self, request: Request) -> bool:
        value = request.headers.get("authorization", "").encode()
        return secrets.compare_digest(hashlib.sha256(value).digest(), self.token_digest)


class Sessions:
    def __init__(self, settings: Settings, client: httpx.AsyncClient,
                 speech_pool: aiohttp.BaseConnector | None = None):
        self.settings = settings
        self.client = client
        self.speech_pool = speech_pool
        self.outbox = (Outbox(client, settings.recordings_bucket, settings.webhook_secret, settings.callback)
                       if settings.recordings_bucket and os.getenv("K_SERVICE") else None)
        self.records: dict[UUID, Session] = {}
        self.ended: dict[UUID, EndedSession] = {}
        self.tasks: set[asyncio.Task] = set()
        self.unsaved: set[bytes] = set()
        self.checkpoint_only = False

    async def cloudflare_relay(self, key_id: str, key_secret: str) -> IceServer:
        response = await self.client.post(
            f"https://rtc.live.cloudflare.com/v1/turn/keys/{key_id}/credentials/generate-ice-servers",
            headers={"Authorization": "Bearer " + key_secret},
            json={"ttl": MEDIA_SECONDS + TOKEN_SECONDS + 180},
        )
        response.raise_for_status()
        payload = response.json()
        entries = payload.get("iceServers") if isinstance(payload, dict) else None
        if isinstance(entries, list):
            for entry in entries:
                if not isinstance(entry, dict) or not isinstance(entry.get("urls"), list):
                    continue
                username, credential = entry.get("username"), entry.get("credential")
                if (CLOUDFLARE_TLS_TURN in entry["urls"] and isinstance(username, str)
                    and 0 < len(username) <= 256 and isinstance(credential, str)
                    and 0 < len(credential) <= 2048):
                    return IceServer(urls=CLOUDFLARE_TLS_TURN, username=username, credential=credential)
        raise ValueError("Cloudflare did not issue TLS TURN credentials")

    def spawn(self, coroutine):
        task = asyncio.create_task(coroutine)
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        return task

    async def shutdown(self, grace_seconds: float = 6):
        for session in list(self.records.values()):
            self.finish(session, "cancelled", "Voice service stopped")

        # Closing a pipeline may enqueue more work (recording, transcript).
        # Share one deadline across generations of tasks.
        deadline = monotonic() + grace_seconds
        while self.tasks and (remaining := deadline - monotonic()) > 0:
            await asyncio.wait(tuple(self.tasks), timeout=remaining)
        if not self.tasks:
            return

        self.checkpoint_only = True
        pending = tuple(self.tasks)
        for task in pending:
            task.cancel()
        _, stalled = await asyncio.wait(pending, timeout=1)
        if stalled:
            logger.warning("{} voice tasks still stopping", len(stalled))
            for task in stalled:
                task.cancel()

        # A callback may still have been waiting for the previous one to send.
        # Persist the original event IDs and payloads before closing HTTP.
        if self.outbox and self.unsaved:
            try:
                async with asyncio.timeout(2):
                    await asyncio.gather(*(self.outbox.defer(body) for body in self.unsaved))
            except TimeoutError:
                logger.warning("Out of time checkpointing voice callbacks")
            finally:
                self.unsaved.clear()

    def queue_event(self, session: Session, kind: EventKind, outcome: str | None = None,
                    artifacts: dict[str, object] | None = None):
        event_id = uuid4()
        call_id = session.provision.callId
        data: dict[str, object] = {
            "version": 1, "id": str(event_id), "callId": str(call_id),
            "type": kind, "occurredAt": timestamp(),
        }
        if outcome is not None:
            data["outcome"] = outcome
            if session.started is not None:
                data["durationSeconds"] = min(MEDIA_SECONDS, int(monotonic() - session.started))
        if artifacts:
            data.update(artifacts)
        body = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode()
        if self.outbox:
            self.unsaved.add(body)
        if self.checkpoint_only:
            return
        previous = session.delivery

        async def deliver():
            if previous is not None:
                await previous
            try:
                await self.send_event(body)
            except Exception as error:
                # Keep a failed callback from breaking all later events on this call.
                logger.warning("Event {} failed ({})", event_id, type(error).__name__)
                if self.outbox and body in self.unsaved:
                    await self.outbox.defer(body)
            self.unsaved.discard(body)

        session.delivery = self.spawn(deliver())

    async def send_event(self, body: bytes, saved: str | None = None):
        retry_after = 0
        for delay in (0, 0.25, 1, 2, 5, 15, 30):
            await asyncio.sleep(max(delay, retry_after))
            retry_after = 0
            try:
                response = await self.client.post(
                    self.settings.callback, content=body,
                    headers=signed_headers(self.settings.webhook_secret, body, str(int(time()))),
                )
                if response.is_success:
                    if self.outbox and saved:
                        await self.outbox.ack(saved)
                    return
                if response.status_code in (408, 429, 503):
                    value = response.headers.get("retry-after", "")
                    retry_after = min(int(value), 120) if value.isdecimal() and len(value) < 8 else 1
                elif response.status_code < 500:
                    break
            except httpx.TransportError:
                pass
            if self.outbox and not saved:
                saved = await self.outbox.defer(body)
                if saved:
                    self.unsaved.discard(body)
        logger.warning("PAI did not acknowledge event {}", json.loads(body)["id"])

    async def recover_events(self):
        if not self.outbox:
            return
        try:
            async for key, body in self.outbox.pending():
                await self.send_event(body, key)
        except Exception as error:
            logger.warning("Event recovery unavailable ({})", type(error).__name__)

    def connected(self, session: Session) -> bool:
        if session.terminal or session.started is not None:
            return False
        session.started = monotonic()
        session.deadline = session.started + MEDIA_SECONDS
        self.queue_event(session, "connected")
        return True

    def finish(self, session: Session, kind: EventKind, outcome: str) -> None:
        if session.terminal:
            return
        session.terminal = True
        # Keep the replay check without retaining the prompt or TURN credentials.
        call_id = session.provision.callId
        self.records.pop(call_id, None)
        self.ended[call_id] = EndedSession(
            monotonic() + RETAIN_SECONDS,
            hashlib.sha256(("Bearer " + session.token).encode()).digest(),
        )
        session.stop.set()
        self.queue_event(session, kind, outcome)

    async def run(self, session: Session, peer: SmallWebRTCConnection):
        def on_finish(outcome: str):
            completed = outcome in {"Peer disconnected", "Idle timeout"} and session.started is not None
            self.finish(session, "completed" if completed else "failed", outcome)

        bucket = self.settings.recordings_bucket
        capture = None
        if session.provision.transcriptOnly:
            capture = CallCapture(record_audio=False)
        elif session.provision.capture and self.settings.can_record:
            capture = CallCapture()
        try:
            if not session.terminal:
                await run_bot(
                    peer, session.provision.agent, self.settings, session.stop,
                    lambda: self.connected(session), on_finish,
                    rehearsal=session.provision.rehearsal,
                    capture=capture,
                    speech_pool=self.speech_pool,
                )
            if not session.terminal:
                self.finish(session, "failed", "Voice pipeline stopped unexpectedly")
        except Exception as error:
            logger.warning("Pipeline stopped for {} ({})", session.provision.callId, type(error).__name__)
            self.finish(session, "failed", "Voice pipeline failed")
        finally:
            try:
                if not self.checkpoint_only:
                    await disconnect_peer(peer)
            finally:
                if capture is not None and session.started is not None:
                    await self.publish_artifacts(session, capture, bucket)

    async def publish_artifacts(self, session: Session, capture: CallCapture, bucket: str | None):
        artifacts: dict[str, object] = {}
        chunks = capture.chunks()
        if len(chunks) == 1:
            artifacts["transcript"] = chunks[0]
        elif chunks:
            for index, chunk in enumerate(chunks):
                self.queue_event(session, "artifacts", artifacts={
                    "transcript": chunk, "part": index, "parts": len(chunks),
                })
        wav = capture.wav() if not self.checkpoint_only else b""
        # The pipeline has stopped. Release up to 38.4 MB of raw audio while
        # uploading the finalized WAV to storage.
        capture.pcm.clear()
        if wav and capture.record_audio and (bucket or self.settings.local_recordings):
            key = recording_key(session.provision.callId)
            try:
                if bucket:
                    await upload_recording(self.client, bucket, key, wav)
                elif self.settings.local_recordings:
                    path = self.settings.local_recordings / f"{session.provision.callId}.wav"

                    def save():
                        with path.open("xb") as file:
                            file.write(wav)

                    await asyncio.to_thread(save)
                artifacts["recordingObjectKey"] = key
            except asyncio.CancelledError:
                artifacts["recordingFailed"] = True
                self.queue_event(session, "artifacts", artifacts=artifacts)
                raise
            except (httpx.HTTPError, ValueError, KeyError, OSError) as error:
                logger.warning("Recording storage failed for {} ({})",
                               session.provision.callId, type(error).__name__)
        if capture.record_audio and "recordingObjectKey" not in artifacts:
            artifacts["recordingFailed"] = True
        if artifacts:
            self.queue_event(session, "artifacts", artifacts=artifacts)

    def expire(self, session: Session):
        if session.terminal or monotonic() < session.deadline:
            return
        if session.started is not None:
            self.finish(session, "completed", "Test call reached its time limit")
        elif session.offered:
            self.finish(session, "failed", "Browser audio did not connect")
        else:
            self.finish(session, "cancelled", "Test credential expired")

    def expire_due(self):
        # Keep references to active sessions out of the long-lived sleep loop.
        for session in list(self.records.values()):
            self.expire(session)
        now = monotonic()
        for call_id, entry in list(self.ended.items()):
            if entry.deadline <= now:
                del self.ended[call_id]

    async def sweep(self):
        while True:
            await asyncio.sleep(1)
            self.expire_due()


def selector_loop() -> asyncio.AbstractEventLoop:
    """Use selector-based socket I/O for the local Windows WebRTC service."""
    return asyncio.SelectorEventLoop()


def create_app(settings: Settings | None = None) -> FastAPI:
    if settings is None:
        if not os.getenv("K_SERVICE"):
            load_dotenv(".env.local")
        load_dotenv()
        settings = Settings.from_env()
    relay_required = bool(os.getenv("K_SERVICE"))
    ice_servers = [IceServer(urls=settings.turn_url, username=settings.turn_username,
                            credential=settings.turn_credential)] if settings.turn_url else None

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Only transport connections are reused. Each call has its own
        # speech client, authorization headers, model state and audio.
        async with (
            httpx.AsyncClient(timeout=3, follow_redirects=False, trust_env=False) as client,
            aiohttp.TCPConnector(keepalive_timeout=45, ttl_dns_cache=120) as speech_pool,
        ):
            sessions = Sessions(settings, client, speech_pool)
            app.state.sessions = sessions
            if sessions.outbox:
                sessions.spawn(sessions.recover_events())
            sweeper = asyncio.create_task(sessions.sweep())
            try:
                yield
            finally:
                sweeper.cancel()
                await asyncio.gather(sweeper, return_exceptions=True)
                await sessions.shutdown()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(
        CORSMiddleware, allow_origins=[settings.pai_origin], allow_methods=["POST"],
        allow_headers=["Authorization", "Content-Type"],
    )

    @app.get("/api/health")
    @app.get("/healthz")
    async def health():
        return {"status": "ok"}

    @app.get("/v1/test-presets")
    async def presets(request: Request, response: Response):
        if not has_token(request, settings.token):
            raise HTTPException(401, "Unauthorized")
        response.headers["cache-control"] = "no-store"
        cartesia = bool(settings.cartesia_key and settings.cartesia_voice_id)
        return {
            "version": 1,
            "controls": True,
            "languages": [
                language for language in LANGUAGES
                if language != "en-hi" or settings.deepgram_model in {"nova-3", "nova-3-general"}
            ],
            "stt": {"provider": "deepgram", "model": settings.deepgram_model},
            "llm": {"provider": "gemini", "model": settings.gemini_model},
            "llmModels": settings.gemini_models,
            "tts": ({"provider": "cartesia", "voice": "default"} if cartesia else
                    {"provider": "deepgram", "voice": next(iter(DEEPGRAM_VOICES))}),
            "voices": [{"id": voice_id, "label": label} for voice_id, label in CARTESIA_VOICES.items()] if cartesia else [],
            "ttsProviders": [{
                "id": "deepgram", "label": "Deepgram Flux", "defaultVoice": next(iter(DEEPGRAM_VOICES)),
                "voices": [{"id": voice, "label": profiles[0]} for voice, profiles in DEEPGRAM_VOICES.items()],
            }, *[
                {"id": provider, "label": label, "defaultVoice": GOOGLE_VOICES[0],
                 "voices": [{"id": voice, "label": voice} for voice in GOOGLE_VOICES]}
                for provider, label in (("gemini", "Gemini Flash-Lite TTS"), ("google", "Google Chirp 3 HD"))
                if provider == "gemini" or settings.google_cloud_tts
            ], *([{
                "id": "elevenlabs", "label": "ElevenLabs", "defaultVoice": "default",
                "voices": [{"id": "default", "label": "Configured ElevenLabs voice"}],
            }] if settings.elevenlabs_enabled else [])],
            **({"recordings": True} if settings.can_record else {}),
        }

    @app.post("/v1/test-sessions")
    async def provision(request: Request, response: Response):
        if not has_token(request, settings.token):
            raise HTTPException(401, "Unauthorized")
        if relay_required and not (ice_servers or settings.cloudflare_turn_key_id):
            raise HTTPException(503, "Hosted browser audio requires a TURN relay")
        payload = await read_payload(request, Provision, MAX_AGENT_REQUEST_BYTES)
        if payload.eventUrl != settings.callback:
            raise HTTPException(422, "Unrecognized callback URL")
        if not settings.supports(payload.agent):
            raise HTTPException(422, "Unsupported agent preset")
        if payload.capture and payload.transcriptOnly:
            raise HTTPException(422, "Choose one capture mode")
        if payload.capture and not settings.can_record:
            raise HTTPException(503, "Call recording storage is unavailable")

        sessions: Sessions = request.app.state.sessions
        if payload.callId in sessions.ended:
            raise HTTPException(409, "Test session already used")
        session = sessions.records.get(payload.callId)
        if session is not None:
            sessions.expire(session)
            if session.provision != payload or session.offered or session.terminal:
                raise HTTPException(409, "Test session already used")
        else:
            active = len(sessions.records)
            if active >= MAX_ACTIVE or active + len(sessions.ended) >= MAX_SESSIONS:
                raise HTTPException(503, "Voice test capacity reached")
            session = Session(payload)
            sessions.records[payload.callId] = session
            if settings.cloudflare_turn_key_id and settings.cloudflare_turn_key_secret:
                session.relay = sessions.spawn(
                    sessions.cloudflare_relay(settings.cloudflare_turn_key_id, settings.cloudflare_turn_key_secret)
                )

        browser_ice = {}
        if session.relay is not None:
            try:
                relay = await asyncio.shield(session.relay)
            except (httpx.HTTPError, ValueError):
                sessions.finish(session, "failed", "TLS TURN credentials unavailable")
                raise HTTPException(503, "TLS TURN credentials unavailable") from None
            if session.terminal:
                raise HTTPException(409, "Test session already ended")
            browser_ice = {"iceServers": [{
                "urls": relay.urls, "username": relay.username, "credential": relay.credential,
            }]}

        response.headers["cache-control"] = "no-store"
        return {
            "version": 1, "token": session.token, "expiresAt": timestamp(session.expires_at),
            "offerUrl": f"{settings.public_origin}/v1/test-sessions/{payload.callId}/offer",
            **browser_ice,
        }

    @app.post("/v1/test-sessions/{call_id}/offer")
    async def offer(call_id: UUID, request: Request, response: Response):
        if request.headers.get("origin") != settings.pai_origin:
            raise HTTPException(403, "Unrecognized browser origin")
        sessions: Sessions = request.app.state.sessions
        session = sessions.records.get(call_id)
        ended = sessions.ended.get(call_id)
        if ended is not None and ended.matches(request):
            raise HTTPException(409, "Test credential already used or expired")
        if session is None or not has_token(request, session.token):
            raise HTTPException(401, "Invalid test credential")
        payload = await read_payload(request, Offer, 136 * 1024)
        sessions.expire(session)
        if session.offered or session.terminal:
            raise HTTPException(409, "Test credential already used or expired")

        session.offered = True
        session.deadline = monotonic() + CONNECT_SECONDS
        call_ice_servers = [await session.relay] if session.relay is not None else ice_servers
        peer = SmallWebRTCConnection(ice_servers=call_ice_servers, connection_timeout_secs=CONNECT_SECONDS)
        accepted = False
        try:
            lines = payload.sdp.splitlines()
            media = [line for line in lines if line.startswith("m=")]
            if not lines or lines[0] != "v=0" or len(media) != 1 or not media[0].startswith("m=audio "):
                raise ValueError("Expected one WebRTC audio track")
            async with asyncio.timeout(12):
                await peer.initialize(payload.sdp, payload.type)
            answer = peer.get_answer()
            if not answer or session.terminal:
                raise ValueError("Session cannot connect")
            if call_ice_servers and not any(" typ relay " in line for line in answer["sdp"].splitlines()):
                raise ValueError("TURN relay did not allocate an audio candidate")
            accepted = True
        except asyncio.CancelledError:
            sessions.finish(session, "failed", "Browser audio negotiation was cancelled")
            raise
        except Exception as error:
            sessions.finish(session, "failed", "Could not negotiate browser audio")
            raise HTTPException(422, "Could not negotiate browser audio") from error
        finally:
            if not accepted:
                await disconnect_peer(peer)
        sessions.spawn(sessions.run(session, peer))
        response.headers["cache-control"] = "no-store"
        return {"type": answer["type"], "sdp": answer["sdp"]}

    @app.get("/v1/test-recordings/{call_id}")
    async def get_recording(call_id: UUID, request: Request):
        if not has_token(request, settings.token):
            raise HTTPException(401, "Unauthorized")
        if not settings.can_record:
            raise HTTPException(404, "Recording unavailable")
        byte_range = request.headers.get("range")
        if byte_range and not re.fullmatch(r"bytes=(?:[0-9]{1,9}-[0-9]{0,9}|-[0-9]{1,9})", byte_range):
            raise HTTPException(416, "Invalid byte range")
        if settings.local_recordings:
            path = settings.local_recordings / f"{call_id}.wav"
            if not path.is_file() or path.is_symlink():
                raise HTTPException(404, "Recording unavailable")
            return FileResponse(path, media_type="audio/wav", headers={"Cache-Control": "private, no-store"})
        if not settings.recordings_bucket:
            raise HTTPException(404, "Recording unavailable")
        sessions: Sessions = request.app.state.sessions
        try:
            stream = await open_recording(sessions.client, settings.recordings_bucket,
                                          recording_key(call_id), byte_range)
        except (httpx.HTTPError, ValueError, KeyError) as error:
            raise HTTPException(502, "Recording unavailable") from error
        if stream.status_code not in (200, 206):
            await stream.aclose()
            status = stream.status_code if stream.status_code in (404, 416) else 502
            return Response(status_code=status, headers={"Cache-Control": "private, no-store"})

        async def content():
            try:
                async for chunk in stream.aiter_raw():
                    yield chunk
            finally:
                await stream.aclose()

        headers = {name: stream.headers[name] for name in ("content-length", "content-range")
                   if name in stream.headers}
        headers.update({"Cache-Control": "private, no-store", "Accept-Ranges": "bytes"})
        return StreamingResponse(content(), status_code=stream.status_code,
                                 media_type="audio/wav", headers=headers)

    @app.delete("/v1/test-sessions/{call_id}", status_code=204)
    async def end(call_id: UUID, request: Request):
        if not has_token(request, settings.token):
            raise HTTPException(401, "Unauthorized")
        sessions: Sessions = request.app.state.sessions
        session = sessions.records.get(call_id)
        if session is not None:
            sessions.finish(
                session, "completed" if session.started is not None else "cancelled",
                "Operator ended the test",
            )
        return Response(status_code=204)

    return app
