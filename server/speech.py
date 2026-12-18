"""Low-latency text and audio boundaries for the HTTP speech pipeline."""

import re
import struct
from asyncio import StreamReader as AsyncStreamReader
from collections.abc import AsyncIterator
from time import monotonic

from aiohttp import StreamReader
from loguru import logger
from pipecat.frames.frames import (
    AggregatedTextFrame,
    CancelFrame,
    EndFrame,
    Frame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TTSAudioRawFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.utils.text.base_text_aggregator import TextType


async def pronounce_terms(text: str, _text_type: TextType | str) -> str:
    """Change pronunciation only at synthesis so transcripts keep the original names."""
    if "PAI" in text:
        text = re.sub(r"\bPAI\b", "पाई" if re.search(r"[\u0900-\u097f]", text) else "Pie", text)
    text = re.sub(r"\b(?:S[ -]?I[ -]?P|एसआईपी)(s?)(?!\w)", r"ess eye pee\1", text)
    return re.sub(r"\b([Aa]) (?=ess eye pee\b)", r"\1n ", text)


class FirstPhrase(FrameProcessor):
    """Start HTTP synthesis on a natural first pause, then use Pipecat's aggregator."""

    def __init__(self, *, hindi: bool = False, opening: bool = False):
        super().__init__(enable_direct_mode=True)
        self.pending: str | None = None
        self.hindi = hindi
        self.opening = opening

    def generation_failed(self, *, recoverable: bool, hindi: bool):
        if self.pending is None:
            # Already interrupted, or the first phrase has gone to synthesis.
            return
        self.pending = None
        if recoverable and self.opening:
            self.pending = (
                "हेलो, मैं PAI की AI असिस्टेंट हूँ। अभी बात कर सकते हैं?"
                if hindi else "Hi, I'm PAI's AI assistant. Is now a good time to talk?"
            )
        elif recoverable:
            self.pending = (
                "सॉरी, मेरी तरफ़ से थोड़ी दिक्कत हुई। एक बार फिर से बोलेंगे?"
                if hindi else "Sorry, I had a technical issue. Could you repeat that?"
            )

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, (InterruptionFrame, CancelFrame)):
            self.pending = None
            self.opening = False
        elif isinstance(frame, UserStartedSpeakingFrame):
            self.opening = False
        elif direction == FrameDirection.DOWNSTREAM:
            if isinstance(frame, LLMFullResponseStartFrame):
                self.pending = None if frame.skip_tts else ""
            elif self.pending is not None and isinstance(frame, LLMTextFrame) and not frame.skip_tts and frame.append_to_context:
                text = self.pending + frame.text
                # A short opener ("Sure," / "हाँ,") shouldn't disable streaming
                # for the rest of the turn. Let Pipecat resolve periods, including
                # initials and decimals. Never cut inside an amount like 1,00,000.
                pause = next((
                    mark for mark in re.finditer(r"[.!?।]|[,;](?=\s)", text)
                    if mark[0] not in ",;" or len(text[:mark.start()].split()) >= 6
                ), None)
                if pause is None and len(text) < 160:
                    self.pending = text
                    return
                self.pending = None
                if pause and pause[0] != ".":
                    first, rest = text[:pause.end()], text[pause.end():]
                    await self.push_frame(AggregatedTextFrame(first, TextType.SENTENCE), direction)
                    if not rest:
                        return
                    text = rest
                frame = LLMTextFrame(text)
            elif isinstance(frame, (LLMFullResponseEndFrame, EndFrame, LLMTextFrame, AggregatedTextFrame)):
                # A successful stream can end with usage metadata but no speech.
                # None denotes an interrupted, skipped or already spoken reply.
                if isinstance(frame, LLMFullResponseEndFrame) and self.pending is not None and not self.pending.strip():
                    self.generation_failed(recoverable=True, hindi=self.hindi)
                buffered, self.pending = self.pending, None
                if isinstance(frame, LLMFullResponseEndFrame):
                    self.opening = False
                if buffered:
                    await self.push_frame(LLMTextFrame(buffered), direction)
        await self.push_frame(frame, direction)


class ReplyTiming(FrameProcessor):
    """Measure one reply per turn. All timestamps use the same monotonic clock."""

    def __init__(self):
        super().__init__(enable_direct_mode=True)
        self.last_speech: float | None = None
        self.started: float | None = None
        self.text: float | None = None
        self.request: float | None = None
        self.opening = False

    def begin(self, *, opening: bool = False):
        self.started = monotonic()
        self.opening = opening
        self.text = self.request = None

    def observe_text(self, frame: Frame):
        if (self.started is not None and self.text is None and isinstance(frame, LLMTextFrame)
                and not frame.skip_tts and frame.text.strip()):
            self.text = monotonic()

    def synthesis_requested(self):
        if self.started is not None and self.request is None:
            self.request = monotonic()

    def report(self):
        start = self.started
        if start is None:
            return
        now = monotonic()
        kind = "opening" if self.opening else "turn"
        metrics = {f"voice_{kind}_to_audio_ms": now - start}
        if not self.opening and self.last_speech is not None and self.last_speech <= start:
            metrics["speech_end_to_turn_ms"] = start - self.last_speech
        if self.text is not None:
            metrics["turn_to_text_ms"] = self.text - start
        if self.request is not None:
            if self.text is not None and self.request >= self.text:
                metrics["text_to_request_ms"] = self.request - self.text
            metrics["request_to_audio_ms"] = now - self.request
        logger.info(" ".join(f"{name}={round(value * 1000)}" for name, value in metrics.items()))
        self.started = self.last_speech = None

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if direction == FrameDirection.DOWNSTREAM:
            if isinstance(frame, VADUserStoppedSpeakingFrame):
                self.last_speech = monotonic() - frame.stop_secs
            elif isinstance(frame, UserStoppedSpeakingFrame):
                self.begin()
            elif isinstance(frame, (UserStartedSpeakingFrame, InterruptionFrame, CancelFrame)):
                self.started = self.last_speech = None
            elif isinstance(frame, TTSAudioRawFrame) and frame.audio:
                self.report()
        await self.push_frame(frame, direction)


async def speech_pcm(stream: StreamReader | AsyncStreamReader) -> AsyncIterator[bytes]:
    """Read mono 24 kHz PCM in at most 40 ms blocks, even across odd HTTP boundaries."""
    header = await stream.readexactly(12)
    if header[:4] != b"RIFF" or header[8:] != b"WAVE":
        raise ValueError("Expected WAV")
    valid = False
    budget = 65536
    while True:
        kind, size = struct.unpack("<4sI", await stream.readexactly(8))
        if kind == b"data":
            if not valid:
                raise ValueError("Missing PCM format")
            break
        padded = size + size % 2
        budget -= 8 + padded
        if budget < 0:
            raise ValueError("Oversized WAV header")
        data = await stream.readexactly(padded)
        if kind == b"fmt ":
            if size < 16 or struct.unpack_from("<HHIIHH", data) != (1, 1, 24000, 48000, 2, 16):
                raise ValueError("Unexpected audio format")
            valid = True
    # Flux advertises 0x7fff0000 for a stream with no known length.
    remaining = None if size in (0x7FFF0000, 0xFFFFFFFF) else size
    tail = b""
    received = False
    while remaining is None or remaining > 0:
        chunk = await stream.read(1920 if remaining is None else min(remaining, 1920))
        if not chunk:
            break
        if remaining is not None:
            remaining -= len(chunk)
        block = tail + chunk
        end = len(block) - len(block) % 2
        tail = block[end:]
        if end:
            received = True
            yield block[:end]
    if tail or remaining or not received:
        raise ValueError("Incomplete synthesis")
