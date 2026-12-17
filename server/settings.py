import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlsplit
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

Preset = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,99}$")]
LanguageCode = Literal["en-IN", "en-US", "hi-IN", "en-hi"]
Rehearsal = Literal["digital_gold", "digital_silver", "mutual_funds", "unknown", "hindi_gold"]
MAX_SYSTEM_PROMPT_BYTES = 1024 * 1024
MAX_AGENT_REQUEST_BYTES = MAX_SYSTEM_PROMPT_BYTES * 6 + 32 * 1024
LANGUAGES = {"en-IN": "Indian English", "en-US": "US English", "hi-IN": "Hindi", "en-hi": "Indian English and Hindi"}
VERIFIED_GEMINI_MODELS = (
    "gemini-3.5-flash-lite", "gemini-3.6-flash", "gemini-3.1-flash-lite", "gemini-2.5-flash-lite",
)
CARTESIA_VOICES = {
    "4459a9a5-69d6-4680-b970-e13dc51845b6": "Siya · Bright conversationalist",
    "e6b71342-48f1-4c70-a13a-d197b176ff24": "Sana · Friendly concierge",
    "6b02ffe5-e3cb-48c0-a023-c72f85953375": "Sneha · Empathetic voice",
    "a81fccdc-5595-4dfc-ae76-4de6a515b8a2": "Meera · Bright companion",
    "910fb75e-1d20-4840-ac63-ac6b26a71bdc": "Dev · Friendly host",
    "4877b818-c7fe-4c89-b1cf-eadf8e23da72": "Rohan · Steady communicator",
}
GOOGLE_VOICES = ("Kore", "Aoede", "Leda", "Zephyr", "Charon", "Puck")
DEEPGRAM_VOICES = {
    "anjali-sienna": ("Anjali / Sienna", "flux-anjali-hi", "flux-sienna-en"),
    "jyoti-haley": ("Jyoti / Haley", "flux-jyoti-hi", "flux-haley-en"),
}
SPEED_LIMITS = {
    "deepgram": (0.5, 1.5),
    "google": (0.25, 2.0),
    "cartesia": (0.6, 1.5),
    "elevenlabs": (0.7, 1.2),
}


class ContractModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)


class SpeechToText(ContractModel):
    provider: Literal["deepgram"]
    model: Preset


class LanguageModel(ContractModel):
    provider: Literal["gemini"]
    model: Preset


class TextToSpeech(ContractModel):
    provider: Literal["cartesia", "deepgram", "google", "gemini", "elevenlabs"]
    voice: Preset
    speed: float | None = Field(default=None, strict=True, allow_inf_nan=False)
    stability: float | None = Field(default=None, strict=True, ge=0, le=1)
    similarityBoost: float | None = Field(default=None, strict=True, ge=0, le=1)

    @model_validator(mode="after")
    def validate_controls(self):
        if self.provider != "elevenlabs" and (self.stability is not None or self.similarityBoost is not None):
            raise ValueError("Stability and similarity boost require ElevenLabs")
        if self.speed is not None:
            limits = SPEED_LIMITS.get(self.provider)
            if not limits or not limits[0] <= self.speed <= limits[1]:
                raise ValueError("Unsupported speed for this speech provider")
            if self.provider == "deepgram" and not (self.speed * 20).is_integer():
                raise ValueError("Flux requires speed increments of 0.05")
        return self


class Agent(ContractModel):
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]
    systemPrompt: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_SYSTEM_PROMPT_BYTES)]
    firstMessage: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)] | None = None
    language: LanguageCode
    stt: SpeechToText
    llm: LanguageModel
    tts: TextToSpeech
    idleTimeoutSeconds: int = Field(default=300, strict=True, ge=5, le=600)

    @field_validator("systemPrompt")
    @classmethod
    def validate_prompt(cls, value: str) -> str:
        if len(value.encode("utf-8")) > MAX_SYSTEM_PROMPT_BYTES or "\x00" in value:
            raise ValueError("Invalid UTF-8 system prompt")
        return value


class Provision(ContractModel):
    version: Literal[1]
    callId: UUID
    agent: Agent
    eventUrl: Annotated[str, StringConstraints(max_length=512)]
    rehearsal: Rehearsal | None = None
    capture: bool = False
    transcriptOnly: bool = False


class Offer(ContractModel):
    type: Literal["offer"]
    sdp: Annotated[str, StringConstraints(min_length=1, max_length=128000)]


def required(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise ValueError(f"Set {name} before starting the voice service")
    return value


def origin(name: str) -> str:
    value = required(name).removesuffix("/")
    parts = urlsplit(value)
    hostname = parts.hostname
    if (not hostname or parts.username or parts.password or parts.path or parts.query
        or parts.fragment or not re.fullmatch(r"[A-Za-z0-9.\-:\[\]]+", parts.netloc)
        or value != f"{parts.scheme}://{parts.netloc}"
        or (parts.scheme != "https" and not (
            parts.scheme == "http" and hostname in {"127.0.0.1", "localhost", "::1"}
        ))):
        raise ValueError(f"{name} must be an HTTPS or loopback HTTP origin")
    _ = parts.port  # Reject malformed ports during startup.
    return value


@dataclass(frozen=True)
class Settings:
    public_origin: str
    pai_origin: str
    token: str = field(repr=False)
    webhook_secret: str = field(repr=False)
    deepgram_key: str = field(repr=False)
    gemini_key: str = field(repr=False)
    cartesia_key: str = field(repr=False)
    cartesia_voice_id: str
    deepgram_model: str = "nova-3"
    gemini_model: str = "gemini-3.5-flash-lite"
    turn_url: str | None = None
    turn_username: str | None = field(default=None, repr=False)
    turn_credential: str | None = field(default=None, repr=False)
    cloudflare_turn_key_id: str | None = None
    cloudflare_turn_key_secret: str | None = field(default=None, repr=False)
    recordings_bucket: str | None = None
    local_recordings: Path | None = None
    google_cloud_tts: bool = False
    elevenlabs_key: str = field(default="", repr=False)
    elevenlabs_voice_id: str = ""

    @property
    def elevenlabs_enabled(self) -> bool:
        return bool(self.elevenlabs_key and re.fullmatch(r"[A-Za-z0-9_-]{1,100}", self.elevenlabs_voice_id))

    @property
    def can_record(self) -> bool:
        return bool(self.recordings_bucket or self.local_recordings)

    @classmethod
    def from_env(cls):
        token = required("VOICE_SERVICE_TOKEN")
        secret = required("VOICE_WEBHOOK_SECRET")
        if min(len(token), len(secret)) < 32 or token == secret or not token.isascii():
            raise ValueError("Set distinct voice secrets of at least 32 characters")
        turn_url = os.getenv("TURN_URL", "").strip()
        turn_username = os.getenv("TURN_USERNAME", "").strip()
        turn_credential = os.getenv("TURN_CREDENTIAL", "").strip()
        cloudflare_key = os.getenv("CLOUDFLARE_TURN_KEY_ID", "").strip()
        cloudflare_secret = os.getenv("CLOUDFLARE_TURN_KEY_SECRET", "").strip()
        recordings_bucket = os.getenv("GCS_CALL_RECORDINGS_BUCKET", "").strip()
        local_recordings = None
        if os.getenv("LOCAL_CALL_RECORDINGS") == "1":
            if os.getenv("K_SERVICE") or recordings_bucket or any(
                urlsplit(origin(name)).hostname not in {"localhost", "127.0.0.1", "::1"}
                for name in ("VOICE_PUBLIC_ORIGIN", "PAI_ORIGIN")
            ):
                raise ValueError("Local recording storage requires loopback origins and no cloud bucket")
            local_recordings = Path(__file__).resolve().parent / "var" / "recordings"
            local_recordings.mkdir(mode=0o700, parents=True, exist_ok=True)
        if recordings_bucket and not re.fullmatch(r"[a-z0-9][a-z0-9_.-]{1,61}[a-z0-9]", recordings_bucket):
            raise ValueError("Invalid call recordings bucket name")
        if any((turn_url, turn_username, turn_credential)) and not (
            all((turn_url, turn_username, turn_credential))
            and turn_url.startswith("turns:")
        ):
            raise ValueError("Configure a TLS TURN URL, username and credential together")
        if (cloudflare_key or cloudflare_secret) and not (
            re.fullmatch(r"[a-f0-9]{32}", cloudflare_key) and cloudflare_secret and not turn_url
        ):
            raise ValueError("Configure both Cloudflare TURN key values or use static TURN")
        return cls(
            public_origin=origin("VOICE_PUBLIC_ORIGIN"),
            pai_origin=origin("PAI_ORIGIN"),
            token=token,
            webhook_secret=secret,
            deepgram_key=required("DEEPGRAM_API_KEY"),
            gemini_key=required("GOOGLE_API_KEY"),
            cartesia_key=os.getenv("CARTESIA_API_KEY", "").strip(),
            cartesia_voice_id=(str(UUID(required("CARTESIA_VOICE_ID")))
                               if os.getenv("CARTESIA_API_KEY", "").strip() and os.getenv("CARTESIA_VOICE_ID")
                               else ""),
            deepgram_model=os.getenv("DEEPGRAM_MODEL", "nova-3"),
            gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
            turn_url=turn_url or None,
            turn_username=turn_username or None,
            turn_credential=turn_credential or None,
            cloudflare_turn_key_id=cloudflare_key or None,
            cloudflare_turn_key_secret=cloudflare_secret or None,
            recordings_bucket=recordings_bucket or None,
            local_recordings=local_recordings,
            google_cloud_tts=os.getenv("GOOGLE_CLOUD_TTS", "1" if os.getenv("K_SERVICE") else "0") == "1",
            elevenlabs_key=os.getenv("ELEVENLABS_API_KEY", "").strip(),
            elevenlabs_voice_id=os.getenv("ELEVENLABS_VOICE_ID", "").strip(),
        )

    @property
    def callback(self) -> str:
        return f"{self.pai_origin}/api/voice/events"

    @property
    def gemini_models(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys((self.gemini_model, *VERIFIED_GEMINI_MODELS)))

    def supports(self, agent: Agent) -> bool:
        voice = agent.tts.voice
        match agent.tts.provider:
            case "deepgram":
                valid_voice = voice in DEEPGRAM_VOICES
            case "google" | "gemini":
                valid_voice = voice in GOOGLE_VOICES and (agent.tts.provider == "gemini" or self.google_cloud_tts)
            case "elevenlabs":
                valid_voice = self.elevenlabs_enabled and voice == "default"
            case "cartesia":
                valid_voice = bool(self.cartesia_key and self.cartesia_voice_id) and (
                    voice in {"default", self.cartesia_voice_id} or voice in CARTESIA_VOICES)
            case _:
                return False
        return (
            agent.stt.model == self.deepgram_model
            and (agent.language != "en-hi" or agent.stt.model in {"nova-3", "nova-3-general"})
            and agent.llm.model in self.gemini_models
            and valid_voice
        )
