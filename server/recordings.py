"""Bounded browser-test artifacts and private Cloud Storage access."""

import asyncio
import io
import json
import os
import wave
from dataclasses import dataclass, field
from functools import lru_cache
from threading import Lock
from urllib.parse import quote
from uuid import UUID

import google.auth
import httpx
from google.auth.exceptions import GoogleAuthError
from google.auth.transport.requests import Request

SAMPLE_RATE = 16000
MAX_AUDIO_BYTES = SAMPLE_RATE * 2 * 2 * 600


def recording_key(call_id: UUID) -> str:
    return f"browser-tests/{call_id}.wav"


@dataclass
class CallCapture:
    record_audio: bool = True
    pcm: bytearray = field(default_factory=bytearray, repr=False)
    turns: list[dict] = field(default_factory=list, repr=False)
    remaining_text_bytes: int = 256_000
    starts: dict[str, int] = field(default_factory=dict)

    def position(self, pending: bytes) -> int:
        return min(MAX_AUDIO_BYTES, len(self.pcm) + len(pending)) * 1000 // (4 * SAMPLE_RATE)

    def append_audio(self, data: bytes) -> None:
        if not self.record_audio:
            return
        remaining = MAX_AUDIO_BYTES - len(self.pcm)
        self.pcm.extend(data[:remaining])

    def append_turn(self, speaker: str, text: str | None, interrupted: bool = False,
                    end_ms: int | None = None) -> None:
        start = self.starts.pop(speaker, None)
        if not text or not text.strip():
            return
        if not self.remaining_text_bytes or len(self.turns) >= 600:
            if self.turns:
                self.turns[-1]["partial"] = True
            return
        raw = text.strip().replace("\x00", "")
        content = raw[:4000].encode()[:self.remaining_text_bytes].decode(errors="ignore")
        if not content:
            if self.turns:
                self.turns[-1]["partial"] = True
            return
        self.remaining_text_bytes -= len(content.encode())
        turn = {"speaker": speaker, "text": content, "interrupted": interrupted, "captured": True}
        if start is not None and end_ms is not None and start < end_ms:
            turn.update(startMs=start, endMs=end_ms)
        if raw != content:
            turn["partial"] = True
        self.turns.append(turn)

    def chunks(self) -> list[list[dict]]:
        # Leave room for the signed event envelope, including escaped JSON.
        chunks: list[list[dict]] = []
        size = 0
        for turn in self.turns:
            length = len(json.dumps(turn, ensure_ascii=False).encode()) + 1
            if not chunks or size + length > 60_000:
                chunks.append([])
                size = 0
            chunks[-1].append(turn)
            size += length
        return chunks

    def wav(self) -> bytes:
        if not self.pcm:
            return b""
        output = io.BytesIO()
        with wave.open(output, "wb") as writer:
            writer.setparams((2, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
            writer.writeframes(self.pcm)
        return output.getvalue()


_credential_lock = Lock()


@lru_cache(maxsize=1)
def local_credentials():
    credentials, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/devstorage.read_write"])
    return credentials


def local_storage_headers() -> dict[str, str]:
    # Local development uses gcloud ADC. Never persist a service-account key.
    try:
        with _credential_lock:
            credentials = local_credentials()
            if not credentials.valid:
                credentials.refresh(Request())
    except GoogleAuthError as error:
        raise ValueError("Local storage authentication unavailable") from error
    if not credentials.token:
        raise ValueError("Missing local storage access token")
    return {"Authorization": "Bearer " + credentials.token}


async def storage_headers(client: httpx.AsyncClient) -> dict[str, str]:
    if not os.getenv("K_SERVICE"):
        return await asyncio.to_thread(local_storage_headers)
    response = await client.get(
        "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token",
        headers={"Metadata-Flavor": "Google"},
    )
    response.raise_for_status()
    return {"Authorization": "Bearer " + response.json()["access_token"]}


async def upload_recording(client: httpx.AsyncClient, bucket: str, key: str, wav: bytes) -> None:
    headers = await storage_headers(client)
    response = await client.post(
        f"https://storage.googleapis.com/upload/storage/v1/b/{bucket}/o",
        params={"uploadType": "media", "name": key, "ifGenerationMatch": 0},
        headers={**headers, "Content-Type": "audio/wav"}, content=wav, timeout=20,
    )
    if response.status_code != 412:
        response.raise_for_status()


async def open_recording(client: httpx.AsyncClient, bucket: str, key: str, byte_range: str | None):
    headers = await storage_headers(client)
    if byte_range:
        headers["Range"] = byte_range
    url = f"https://storage.googleapis.com/storage/v1/b/{bucket}/o/{quote(key, safe='')}"
    request = client.build_request("GET", url, params={"alt": "media"}, headers=headers)
    return await client.send(request, stream=True)
