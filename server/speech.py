"""Low-latency text and audio boundaries for the HTTP speech pipeline."""

import re
import struct
from collections.abc import AsyncIterator
from time import monotonic

from aiohttp import StreamReader
from loguru import logger
from pipecat.frames.frames import (
    AggregatedTextFrame, CancelFrame, EndFrame, Frame, InterruptionFrame,
    LLMFullResponseEndFrame, LLMFullResponseStartFrame, LLMTextFrame,
    TTSAudioRawFrame, UserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.utils.text.base_text_aggregator import TextType


class FirstPhrase(FrameProcessor):
    """Start HTTP synthesis on a natural first pause, then use Pipecat's aggregator."""

    def __init__(self):
        super().__init__(enable_direct_mode=True)
        self.pending: str | None = None

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, (InterruptionFrame, CancelFrame)):
            self.pending = None
        elif direction == FrameDirection.DOWNSTREAM:
            if isinstance(frame, LLMFullResponseStartFrame):
                self.pending = None if frame.skip_tts else ""
            elif self.pending is not None and isinstance(frame, LLMTextFrame) and not frame.skip_tts and frame.append_to_context:
                text = self.pending + frame.text
                # Periods need lookahead (initials, amounts). Never cut inside 1,00,000.
                pause = re.search(r"[.!?।]|[,;](?=\s)", text)
                if pause is None and len(text) < 160:
                    self.pending = text
                    return
                self.pending = None
                if pause and pause[0] != "." and (pause[0] in "!?।" or len(text[:pause.start()].split()) >= 6):
                    first, rest = text[:pause.end()], text[pause.end():]
                    await self.push_frame(AggregatedTextFrame(first, TextType.SENTENCE), direction)
                    if not rest:
                        return
                    text = rest
                frame = LLMTextFrame(text)
            elif isinstance(frame, (LLMFullResponseEndFrame, EndFrame, LLMTextFrame, AggregatedTextFrame)):
                buffered, self.pending = self.pending, None
                if buffered:
                    await self.push_frame(LLMTextFrame(buffered), direction)
        await self.push_frame(frame, direction)


class ReplyTiming(FrameProcessor):
    """Measure pipeline time to first playable frame without logging conversation data."""

    def __init__(self):
        super().__init__(enable_direct_mode=True)
        self.stopped: float | None = None

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if direction == FrameDirection.DOWNSTREAM:
            if isinstance(frame, UserStoppedSpeakingFrame):
                self.stopped = monotonic()
            elif isinstance(frame, (InterruptionFrame, CancelFrame)):
                self.stopped = None
            elif isinstance(frame, TTSAudioRawFrame) and self.stopped is not None:
                logger.info("voice_turn_to_audio_ms={}", round((monotonic() - self.stopped) * 1000))
                self.stopped = None
        await self.push_frame(frame, direction)


async def speech_pcm(stream: StreamReader) -> AsyncIterator[bytes]:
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
