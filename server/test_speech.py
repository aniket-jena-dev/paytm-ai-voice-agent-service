import asyncio
import struct
import unittest
from unittest.mock import AsyncMock, patch

from pipecat.frames.frames import (
    AggregatedTextFrame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TTSAudioRawFrame,
    UserStoppedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection

from speech import FirstPhrase, ReplyTiming, pronounce_terms, speech_pcm


def wav(size, channels=1):
    return struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", size + 36, b"WAVE", b"fmt ", 16,
                       1, channels, 24000, 48000, 2, 16, b"data", size)


class SpeechTests(unittest.IsolatedAsyncioTestCase):
    async def test_voice_pronunciation(self):
        for phrase, spoken in (
            ("I'm Meera from PAI.", "I'm Meera from Pie."),
            ("PAI’s AI assistant", "Pie’s AI assistant"),
            ("मैं PAI से मीरा हूँ।", "मैं पाई से मीरा हूँ।"),
            ("PAID", "PAID"),
            ("A SIP, or two SIPs?", "An ess eye pee, or two ess eye pees?"),
            ("हाँ, SIP बंद कर सकते हैं।", "हाँ, ess eye pee बंद कर सकते हैं।"),
            ("S-I-P और एसआईपी", "ess eye pee और ess eye pee"),
            ("Take a sip. SIPHON", "Take a sip. SIPHON"),
        ):
            self.assertEqual(await pronounce_terms(phrase, "sentence"), spoken)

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

    async def test_short_opener_does_not_block_next_phrase_or_split_amount(self):
        processor = FirstPhrase()
        with patch.object(processor, "push_frame", new_callable=AsyncMock) as push:
            for frame in (LLMFullResponseStartFrame(), LLMTextFrame("हाँ, "),
                          LLMTextFrame("अगर आप ₹1,00,000 की बात कर रहे हैं,"), LLMTextFrame(" तो")):
                await processor.process_frame(frame, FrameDirection.DOWNSTREAM)
        first = push.await_args_list[1].args[0]
        self.assertIsInstance(first, AggregatedTextFrame)
        self.assertEqual(first.text, "हाँ, अगर आप ₹1,00,000 की बात कर रहे हैं,")
        self.assertEqual(push.await_args_list[2].args[0].text, " तो")

    async def test_failed_generation_never_flushes_unfinished_answer(self):
        processor = FirstPhrase()
        with patch.object(processor, "push_frame", new_callable=AsyncMock) as push:
            for recoverable, hindi, text in (
                (True, False, "The price is"),
                (True, True, "इसमें आपको"),
                (False, False, "Partial"),
                (True, False, "Finished!"),
            ):
                await processor.process_frame(LLMFullResponseStartFrame(), FrameDirection.DOWNSTREAM)
                await processor.process_frame(LLMTextFrame(text), FrameDirection.DOWNSTREAM)
                processor.generation_failed(recoverable=recoverable, hindi=hindi)
                await processor.process_frame(LLMFullResponseEndFrame(), FrameDirection.DOWNSTREAM)
            spoken = [c.args[0].text for c in push.await_args_list if hasattr(c.args[0], "text")]
            self.assertEqual(len(spoken), 3)
            self.assertIn("repeat", spoken[0])
            self.assertIn("फिर से", spoken[1])
            self.assertEqual(spoken[2], "Finished!")

    async def test_missing_opening_greets_once_then_asks_for_repeat_on_next_failure(self):
        processor = FirstPhrase(opening=True)
        with patch.object(processor, "push_frame", new_callable=AsyncMock) as push:
            for _ in range(2):
                await processor.process_frame(LLMFullResponseStartFrame(), FrameDirection.DOWNSTREAM)
                processor.generation_failed(recoverable=True, hindi=False)
                await processor.process_frame(LLMFullResponseEndFrame(), FrameDirection.DOWNSTREAM)
        spoken = [c.args[0].text for c in push.await_args_list if hasattr(c.args[0], "text")]
        self.assertEqual(len(spoken), 2)
        self.assertIn("AI assistant", spoken[0])
        self.assertIn("repeat", spoken[1])

    async def test_only_uninterrupted_empty_response_asks_for_a_repeat(self):
        processor = FirstPhrase(hindi=True)
        skipped = LLMFullResponseStartFrame()
        skipped.skip_tts = True
        with patch.object(processor, "push_frame", new_callable=AsyncMock) as push:
            for frame in (LLMFullResponseStartFrame(), LLMTextFrame("  "), LLMFullResponseEndFrame(),
                          LLMFullResponseStartFrame(), InterruptionFrame(), LLMFullResponseEndFrame(),
                          skipped, LLMFullResponseEndFrame()):
                await processor.process_frame(frame, FrameDirection.DOWNSTREAM)
        spoken = [c.args[0].text for c in push.await_args_list if hasattr(c.args[0], "text")]
        self.assertEqual(len(spoken), 1)
        self.assertIn("फिर से", spoken[0])

    async def test_timing_splits_waits_and_excludes_text(self):
        timing = ReplyTiming()
        with (
            patch.object(timing, "push_frame", new_callable=AsyncMock),
            patch("speech.monotonic", side_effect=[1., 1.4, 2., 2.1, 2.6]),
            patch("speech.logger") as log,
        ):
            await timing.process_frame(VADUserStoppedSpeakingFrame(stop_secs=0.2), FrameDirection.DOWNSTREAM)
            await timing.process_frame(UserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
            timing.observe_text(LLMTextFrame("private"))
            timing.observe_text(LLMTextFrame("content"))
            timing.synthesis_requested()
            timing.synthesis_requested()
            await timing.process_frame(TTSAudioRawFrame(b"12", 24000, 1), FrameDirection.DOWNSTREAM)
            log.info.assert_called_once_with(
                "voice_turn_to_audio_ms=1200 speech_end_to_turn_ms=600 turn_to_text_ms=600 "
                "text_to_request_ms=100 request_to_audio_ms=500"
            )

    async def test_interrupted_audio_is_not_timed_and_opening_is_separate(self):
        timing = ReplyTiming()
        with patch.object(timing, "push_frame", new_callable=AsyncMock), patch("speech.logger") as log:
            timing.begin()
            timing.observe_text(LLMTextFrame("interrupted"))
            await timing.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
            await timing.process_frame(TTSAudioRawFrame(b"12", 24000, 1), FrameDirection.DOWNSTREAM)
            log.info.assert_not_called()
            with patch("speech.monotonic", side_effect=[1., 1.25]):
                timing.begin(opening=True)
                await timing.process_frame(TTSAudioRawFrame(b"34", 24000, 1), FrameDirection.DOWNSTREAM)
            log.info.assert_called_once_with("voice_opening_to_audio_ms=250")

    async def test_only_first_audio_per_turn_logs_timing(self):
        timing = ReplyTiming()
        with patch.object(timing, "push_frame", new_callable=AsyncMock) as push, patch("speech.logger") as log:
            for frame in (UserStoppedSpeakingFrame(), TTSAudioRawFrame(b"12", 24000, 1),
                          TTSAudioRawFrame(b"34", 24000, 1)):
                await timing.process_frame(frame, FrameDirection.DOWNSTREAM)
            log.info.assert_called_once()
            self.assertEqual(push.await_count, 3)
