import asyncio
import struct
import unittest
from unittest.mock import AsyncMock, patch

from pipecat.frames.frames import (
    AggregatedTextFrame, InterruptionFrame, LLMFullResponseEndFrame,
    LLMFullResponseStartFrame, LLMTextFrame, TTSAudioRawFrame, UserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection

from speech import FirstPhrase, ReplyTiming, speech_pcm


def wav(size, channels=1):
    return struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", size + 36, b"WAVE", b"fmt ", 16,
                       1, channels, 24000, 48000, 2, 16, b"data", size)


class SpeechTests(unittest.IsolatedAsyncioTestCase):
    async def test_first_audio_before_eof_and_odd_chunk_alignment(self):
        for size in (6, 0x7FFF0000):
            stream = asyncio.StreamReader()
            stream.feed_data(wav(size) + b"123")
            audio = speech_pcm(stream)
            self.assertEqual(await asyncio.wait_for(anext(audio), 1), b"12")
            stream.feed_data(b"456")
            stream.feed_eof()
            self.assertEqual([block async for block in audio], [b"3456"])

    async def test_bad_audio(self):
        for data in (wav(4) + b"12", wav(2, 2) + b"12", wav(0), wav(0x7FFF0000) + b"1"):
            stream = asyncio.StreamReader()
            stream.feed_data(data)
            stream.feed_eof()
            with self.assertRaises(ValueError):
                _ = [block async for block in speech_pcm(stream)]

    async def test_bilingual_boundary_and_interruption(self):
        processor = FirstPhrase()
        start = LLMFullResponseStartFrame
        with patch.object(processor, "push_frame", new_callable=AsyncMock) as push:
            for frame in (start(), LLMTextFrame("ठीक है"), LLMTextFrame("। आगे"),
                          start(), LLMTextFrame("cancel this"), InterruptionFrame(),
                          start(), LLMTextFrame("You can check the amount of ₹1,00,000,"),
                          LLMTextFrame(" then continue."), start(), LLMTextFrame("No punctuation"),
                          LLMFullResponseEndFrame()):
                await processor.process_frame(frame, FrameDirection.DOWNSTREAM)
        spoken = [c.args[0] for c in push.await_args_list if hasattr(c.args[0], "text")]
        self.assertIsInstance(spoken[0], AggregatedTextFrame)
        self.assertIsInstance(spoken[2], AggregatedTextFrame)
        self.assertEqual([f.text for f in spoken], [
            "ठीक है।", " आगे", "You can check the amount of ₹1,00,000,", " then continue.", "No punctuation"])

    async def test_only_first_audio_per_turn_logs_timing(self):
        timing = ReplyTiming()
        with patch.object(timing, "push_frame", new_callable=AsyncMock) as push, patch("speech.logger") as log:
            for frame in (UserStoppedSpeakingFrame(), TTSAudioRawFrame(b"12", 24000, 1),
                          TTSAudioRawFrame(b"34", 24000, 1)):
                await timing.process_frame(frame, FrameDirection.DOWNSTREAM)
            log.info.assert_called_once()
            self.assertEqual(push.await_count, 3)
