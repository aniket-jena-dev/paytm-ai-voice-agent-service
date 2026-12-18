import asyncio
import hashlib
import hmac
import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from unittest.mock import AsyncMock, Mock, patch
from uuid import uuid4

import aiohttp
import httpx
from google.genai.errors import ServerError
from aiortc import AudioStreamTrack, RTCConfiguration, RTCPeerConnection, RTCSessionDescription
from fastapi.testclient import TestClient
from pipecat.frames.frames import (
    ErrorFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    STTMetadataFrame,
    TranscriptionFinalizedFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSUpdateSettingsFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor, FrameProcessorSetup
from pipecat.services.cartesia.tts import GenerationConfig
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.elevenlabs.tts import ElevenLabsTTSService
from pipecat.transcriptions.language import Language
from pipecat.turns.user_stop.speech_timeout_user_turn_stop_strategy import (
    SpeechTimeoutUserTurnStopStrategy,
)
from pipecat.utils.asyncio.task_manager import TaskManager
from pipecat.utils.errors import ErrorCategory

from bot import (
    BILINGUAL_FINAL_PAUSE,
    BILINGUAL_TRANSCRIPT_WAIT,
    BILINGUAL_VAD_STOP,
    BilingualSpeech,
    DeepgramFluxTTS,
    RehearsalTTS,
    VoiceGoogleLLMService,
    campaign_model,
    provider_error_ends_call,
    run_bot,
    speech_service,
)
from outbox import Outbox
from speech import FirstPhrase
from recordings import CallCapture, recording_key
from service import CLOUDFLARE_TLS_TURN, Session, Sessions, create_app, disconnect_peer
from settings import Provision, Settings

SETTINGS = Settings(
    public_origin="http://127.0.0.1:7860",
    pai_origin="http://localhost:3044",
    token="test-service-auth-token-" + "a" * 32,
    webhook_secret="test-webhook-secret-" + "b" * 32,
    deepgram_key="fixture",
    gemini_key="fixture",
    cartesia_key="fixture",
    cartesia_voice_id=str(uuid4()),
)
HEADERS = {"Authorization": "Bearer " + SETTINGS.token}
SESSIONS = "/v1/test-sessions"


def payload():
    return {
        "version": 1,
        "callId": str(uuid4()),
        "eventUrl": SETTINGS.callback,
        "agent": {
            "name": "Synthetic PAI test",
            "systemPrompt": "Answer brief test questions.",
            "firstMessage": "Hello from the voice test.",
            "language": "en-IN",
            "stt": {"provider": "deepgram", "model": SETTINGS.deepgram_model},
            "llm": {"provider": "gemini", "model": SETTINGS.gemini_model},
            "tts": {"provider": "cartesia", "voice": "default"},
        },
    }


class ContractTests(unittest.TestCase):
    def test_no_cartesia(self):
        settings = replace(SETTINGS, cartesia_key="", cartesia_voice_id="")
        with TestClient(create_app(settings)) as client:
            presets = client.get("/v1/test-presets", headers=HEADERS).json()
            self.assertEqual(presets["tts"]["provider"], "deepgram")
            request = payload()
            self.assertFalse(settings.supports(Provision.model_validate(request).agent))
            request["agent"]["tts"] = presets["tts"]
            self.assertTrue(settings.supports(Provision.model_validate(request).agent))

    def test_long_bilingual_capture(self):
        capture = CallCapture()
        for i in range(135):
            capture.starts["caller"] = i * 500
            capture.append_turn("caller", "हिंदी English " * 50, i % 2 == 0, i * 500 + 300)
        chunks = capture.chunks()
        self.assertGreater(len(chunks), 1)
        self.assertEqual(sum(map(len, chunks)), 135)
        self.assertEqual(capture.turns[-1]["startMs"], 67000)
        self.assertTrue(capture.turns[-1]["interrupted"])
        for chunk in chunks:
            self.assertLess(len(json.dumps(chunk, ensure_ascii=False).encode()), 64000)
        capture.append_turn("agent", "x"*5000)
        self.assertTrue(capture.turns[-1]["partial"])

    def setUp(self):
        self.patcher = patch("service.httpx.AsyncClient.post", new_callable=AsyncMock)
        self.callback = self.patcher.start()
        self.addCleanup(self.patcher.stop)
        self.callback.return_value = httpx.Response(200)
        self.app = create_app(SETTINGS)
        self.client = TestClient(self.app)
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)

    def test_auth_and_presets(self):
        self.assertEqual(self.client.get("/v1/test-presets").status_code, 401)
        presets = self.client.get("/v1/test-presets", headers=HEADERS).json()
        self.assertTrue(presets["controls"])
        self.assertNotIn("elevenlabs", {item["id"] for item in presets["ttsProviders"]})
        self.assertEqual(presets["tts"], {"provider": "cartesia", "voice": "default"})
        self.assertEqual(self.client.post(SESSIONS, json=payload()).status_code, 401)
        wrong_callback = {**payload(), "eventUrl": SETTINGS.callback + "/other"}
        self.assertEqual(self.client.post(SESSIONS, json=wrong_callback, headers=HEADERS).status_code, 422)
        unsupported = payload()
        unsupported["agent"]["llm"]["model"] = "model-from-a-different-service"
        self.assertEqual(self.client.post(SESSIONS, json=unsupported, headers=HEADERS).status_code, 422)

    def test_invalid_controls_are_rejected_before_connection(self):
        self.assertEqual(Provision.model_validate(payload()).agent.idleTimeoutSeconds, 300)
        for timeout in (4, 601, "5", 8.5, True):
            data = payload()
            data["agent"]["idleTimeoutSeconds"] = timeout
            self.assertEqual(self.client.post(SESSIONS, json=data, headers=HEADERS).status_code, 422)
        for controls in (
            {"provider": "cartesia", "speed": 0.59}, {"provider": "cartesia", "speed": "1"},
            {"provider": "cartesia", "speed": True}, {"provider": "cartesia", "stability": 0},
            {"provider": "cartesia", "similarityBoost": 0.7},
            {"provider": "deepgram", "voice": "anjali-sienna", "speed": 1.02},
            {"provider": "gemini", "voice": "Kore", "speed": 1},
            {"provider": "google", "voice": "Kore", "speed": 2.1},
            {"provider": "elevenlabs", "stability": -0.1}, {"provider": "elevenlabs", "similarityBoost": 1.1},
        ):
            data = payload()
            data["agent"]["tts"].update(controls)
            with self.assertRaises(ValueError):
                Provision.model_validate(data)

    def test_elevenlabs_requires_configured_voice_and_key(self):
        data = payload()
        data["agent"]["tts"] = {"provider": "elevenlabs", "voice": "default", "stability": 0,
                                "similarityBoost": 1, "speed": 1.2}
        data["agent"]["idleTimeoutSeconds"] = 5
        self.assertEqual(self.client.post(SESSIONS, json=data, headers=HEADERS).status_code, 422)
        configured = replace(SETTINGS, elevenlabs_voice_id="private-voice", elevenlabs_key="private-key")
        with TestClient(create_app(configured)) as client:
            presets = client.get("/v1/test-presets", headers=HEADERS)
            self.assertNotIn("private-", presets.text)
            self.assertIn("elevenlabs", {item["id"] for item in presets.json()["ttsProviders"]})
            self.assertEqual(client.post(SESSIONS, json=data, headers=HEADERS).status_code, 200)
            data["agent"]["tts"]["voice"] = "another"
            self.assertEqual(client.post(SESSIONS, json=data, headers=HEADERS).status_code, 422)

    def test_deepgram_only_accepts_advertised_voice_pairs(self):
        presets = self.client.get("/v1/test-presets", headers=HEADERS).json()
        provider = next(entry for entry in presets["ttsProviders"] if entry["id"] == "deepgram")
        config = payload()
        config["agent"]["language"] = "en-hi"
        config["agent"]["tts"] = {"provider": "deepgram", "voice": provider["defaultVoice"]}
        self.assertEqual(self.client.post(SESSIONS, json=config, headers=HEADERS).status_code, 200)
        config["agent"]["tts"]["voice"] = "default"
        self.assertEqual(self.client.post(SESSIONS, json=config, headers=HEADERS).status_code, 422)

    def test_local_bucket_uses_adc(self):
        from recordings import local_credentials, storage_headers
        local_credentials.cache_clear()
        self.addCleanup(local_credentials.cache_clear)
        with patch.dict("os.environ", {"K_SERVICE": ""}), patch("recordings.google.auth.default") as adc:
            credentials = adc.return_value = (Mock(token="example", valid=False), None)
            self.assertEqual(asyncio.run(storage_headers(AsyncMock())), {"Authorization": "Bearer example"})
            credentials[0].valid = True
            self.assertEqual(asyncio.run(storage_headers(AsyncMock())), {"Authorization": "Bearer example"})
            adc.assert_called_once()
            credentials[0].refresh.assert_called_once()

    def test_local_playback_and_provider_catalog(self):
        with TemporaryDirectory() as directory, TestClient(create_app(
            replace(SETTINGS, local_recordings=Path(directory), google_cloud_tts=True)
        )) as local:
            catalog = local.get("/v1/test-presets", headers=HEADERS).json()
            self.assertTrue(catalog["recordings"])
            for provider in ("google", "gemini"):
                item = next(row for row in catalog["ttsProviders"] if row["id"] == provider)
                config = payload()
                config["agent"]["tts"] = {"provider": provider, "voice": item["defaultVoice"]}
                self.assertEqual(local.post(SESSIONS, json=config, headers=HEADERS).status_code, 200)
                config["agent"]["tts"]["voice"] = "unknown"
                self.assertFalse(replace(SETTINGS, google_cloud_tts=True).supports(Provision.model_validate(config).agent))
            call_id = uuid4()
            (Path(directory) / f"{call_id}.wav").write_bytes(b"RIFFtest")
            url = f"/v1/test-recordings/{call_id}"
            self.assertEqual(local.get(url).status_code, 401)
            audio = local.get(url, headers={**HEADERS, "Range": "bytes=0-3"})
            self.assertEqual(audio.status_code, 206)
            self.assertEqual(audio.content, b"RIFF")

    def test_recording_requires_storage_and_server_authentication(self):
        transcript = self.client.post(SESSIONS, json={**payload(), "transcriptOnly": True}, headers=HEADERS)
        self.assertEqual(transcript.status_code, 200)
        both = self.client.post(SESSIONS, json={**payload(), "transcriptOnly": True, "capture": True}, headers=HEADERS)
        self.assertEqual(both.status_code, 422)
        text = CallCapture(record_audio=False)
        text.append_audio(b"1234")
        text.append_turn("caller", "Hello")
        self.assertEqual(text.wav(), b"")
        self.assertEqual(text.turns[0]["text"], "Hello")
        call = self.client.post(SESSIONS, json={**payload(), "capture": True}, headers=HEADERS)
        self.assertEqual(call.status_code, 503)
        self.assertNotIn("recordings", self.client.get("/v1/test-presets", headers=HEADERS).json())
        route = "/v1/test-recordings/" + str(uuid4())
        self.assertEqual(self.client.get(route).status_code, 401)
        self.assertEqual(self.client.get(route, headers=HEADERS).status_code, 404)

        configured = replace(SETTINGS, recordings_bucket="private-test-recordings")
        class PartialAudio(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b"RIFF"

        with TestClient(create_app(configured)) as hosted:
            self.assertTrue(hosted.get("/v1/test-presets", headers=HEADERS).json()["recordings"])
            self.assertEqual(hosted.post(SESSIONS, json={**payload(), "capture": True}, headers=HEADERS).status_code, 200)
            with patch("service.open_recording", new_callable=AsyncMock) as storage:
                storage.return_value = httpx.Response(
                    206, headers={"Content-Range": "bytes 0-3/256"}, stream=PartialAudio(),
                )
                result = hosted.get(route, headers={**HEADERS, "Range": "bytes=0-3"})
                self.assertEqual(result.status_code, 206)
                self.assertEqual(result.content, b"RIFF")
                self.assertEqual(result.headers["Cache-Control"], "private, no-store")
                assert storage.await_args is not None
                self.assertEqual(storage.await_args.args[-1], "bytes=0-3")

    def test_cloud_run_requires_a_relay_before_creating_test_sessions(self):
        with patch.dict("os.environ", {"K_SERVICE": "pai-voice-agent"}):
            with TestClient(create_app(SETTINGS)) as hosted:
                self.assertEqual(hosted.get("/api/health").status_code, 200)
                response = hosted.post(SESSIONS, json=payload(), headers=HEADERS)
                self.assertEqual(response.status_code, 503)
                self.assertIn("TURN relay", response.json()["detail"])

    def test_cloudflare_relay_issues_one_short_lived_tls_credential_per_session(self):
        settings = replace(SETTINGS, cloudflare_turn_key_id="a" * 32, cloudflare_turn_key_secret="fixture-key")
        tls = {"urls": [CLOUDFLARE_TLS_TURN], "username": "short-lived-user", "credential": "short-lived-password"}
        self.callback.return_value = httpx.Response(
            201, request=httpx.Request("POST", "https://rtc.live.cloudflare.com"), json={"iceServers": [tls]},
        )
        with patch.dict("os.environ", {"K_SERVICE": "pai-voice-agent"}):
            with TestClient(create_app(settings)) as hosted:
                body = payload()
                self.assertEqual(hosted.post(SESSIONS, json=body).status_code, 401)
                self.callback.assert_not_called()
                first = hosted.post(SESSIONS, json=body, headers=HEADERS)
                self.assertEqual(first.status_code, 200)
                self.assertEqual(first.json()["iceServers"], [{**tls, "urls": CLOUDFLARE_TLS_TURN}])
                self.assertNotIn("fixture-key", first.text)
                self.assertEqual(hosted.post(SESSIONS, json=body, headers=HEADERS).json(), first.json())
                self.callback.assert_awaited_once_with(
                    "https://rtc.live.cloudflare.com/v1/turn/keys/" + "a" * 32 + "/credentials/generate-ice-servers",
                    headers={"Authorization": "Bearer fixture-key"},
                    json={"ttl": 900},
                )

    def test_advertised_gemini_models_can_provision(self):
        presets = self.client.get("/v1/test-presets", headers=HEADERS).json()
        self.assertEqual(presets["llmModels"][0], presets["llm"]["model"])
        self.assertIn("gemini-3.6-flash", presets["llmModels"])
        self.assertIn("gemini-3.1-flash-lite", presets["llmModels"])
        self.assertIn("gemini-2.5-flash-lite", presets["llmModels"])
        for model in presets["llmModels"]:
            data = payload()
            data["agent"]["llm"]["model"] = model
            self.assertEqual(self.client.post(SESSIONS, json=data, headers=HEADERS).status_code, 200)
            self.assertEqual(self.client.delete(f"{SESSIONS}/{data['callId']}", headers=HEADERS).status_code, 204)

    def test_only_advertised_and_configured_voices_are_accepted(self):
        presets = self.client.get("/v1/test-presets", headers=HEADERS).json()
        voices = presets["voices"]
        self.assertGreaterEqual(len(voices), 2)
        for voice_id in ["default", SETTINGS.cartesia_voice_id, *(voice["id"] for voice in voices)]:
            data = payload()
            data["agent"]["tts"]["voice"] = voice_id
            self.assertEqual(self.client.post(SESSIONS, json=data, headers=HEADERS).status_code, 200)
            self.assertEqual(self.client.delete(f"{SESSIONS}/{data['callId']}", headers=HEADERS).status_code, 204)

        data = payload()
        data["agent"]["tts"]["voice"] = str(uuid4())
        self.assertEqual(self.client.post(SESSIONS, json=data, headers=HEADERS).status_code, 422)

    def test_large_prompt_without_a_first_message(self):
        data = payload()
        data["agent"].pop("firstMessage")
        data["agent"]["systemPrompt"] = "क" * 250_000
        self.assertEqual(self.client.post(SESSIONS, json=data, headers=HEADERS).status_code, 200)
        data["agent"]["systemPrompt"] = "क" * 400_000
        self.assertEqual(self.client.post(SESSIONS, json=data, headers=HEADERS).status_code, 422)

    def test_idempotent_create_and_end(self):
        data = payload()
        first = self.client.post(SESSIONS, json=data, headers=HEADERS)
        self.assertEqual(first.status_code, 200)
        self.assertEqual(first.json(), self.client.post(SESSIONS, json=data, headers=HEADERS).json())
        data["agent"]["firstMessage"] = "Changed while provisioning"
        self.assertEqual(self.client.post(SESSIONS, json=data, headers=HEADERS).status_code, 409)
        endpoint = f"{SESSIONS}/{data['callId']}"
        self.assertEqual(self.client.delete(endpoint, headers=HEADERS).status_code, 204)
        self.assertEqual(self.client.delete(endpoint, headers=HEADERS).status_code, 204)
        self.assertEqual(self.client.post(SESSIONS, json=data, headers=HEADERS).status_code, 409)
        sessions: Sessions = self.app.state.sessions
        self.assertFalse(sessions.records, "Ended calls must not retain the original agent prompt")
        token = first.json()["token"]
        for supplied, status in [(token, 409), ("unrelated", 401)]:
            response = self.client.post(
                endpoint + "/offer", json={"type": "offer", "sdp": "invalid"},
                headers={"Authorization": "Bearer " + supplied, "Origin": SETTINGS.pai_origin},
            )
            self.assertEqual(response.status_code, status)

    def test_failed_offer_disconnect_preserves_error(self):
        data = payload()
        token = self.client.post(SESSIONS, json=data, headers=HEADERS).json()["token"]
        peer = AsyncMock()
        peer.disconnect.side_effect = RuntimeError("peer already closed")
        with patch("service.SmallWebRTCConnection", return_value=peer):
            response = self.client.post(
                f"{SESSIONS}/{data['callId']}/offer", json={"type": "offer", "sdp": "invalid"},
                headers={"Authorization": "Bearer " + token, "Origin": SETTINGS.pai_origin},
            )
        self.assertEqual(response.status_code, 422)
        peer.disconnect.assert_awaited_once()

    def test_origin_and_single_offer(self):
        data = payload()
        provisioned = self.client.post(SESSIONS, json=data, headers=HEADERS).json()
        endpoint = f"{SESSIONS}/{data['callId']}/offer"
        browser_headers = {"Authorization": "Bearer " + provisioned["token"]}
        offer = {"type": "offer", "sdp": "invalid"}
        self.assertEqual(self.client.post(endpoint, json=offer, headers=browser_headers).status_code, 403)
        browser_headers["Origin"] = SETTINGS.pai_origin
        self.assertEqual(self.client.post(endpoint, json=offer, headers=browser_headers).status_code, 422)
        self.assertEqual(self.client.post(endpoint, json=offer, headers=browser_headers).status_code, 409)

    def test_non_trickle_audio_offer(self):
        async def negotiate():
            data = payload()
            provisioned = self.client.post(SESSIONS, json=data, headers=HEADERS).json()
            # Restrict ICE to host candidates. No public STUN during the local test.
            browser = RTCPeerConnection(RTCConfiguration(iceServers=[]))
            browser.addTrack(AudioStreamTrack())
            try:
                await browser.setLocalDescription(await browser.createOffer())
                description = browser.localDescription
                response = self.client.post(
                    f"{SESSIONS}/{data['callId']}/offer",
                    json={"type": description.type, "sdp": description.sdp},
                    headers={"Authorization": "Bearer " + provisioned["token"], "Origin": SETTINGS.pai_origin},
                )
                self.assertEqual(response.status_code, 200)
                await browser.setRemoteDescription(RTCSessionDescription(**response.json()))
                async with asyncio.timeout(10):
                    while browser.connectionState != "connected":
                        await asyncio.sleep(0.02)
                self.assertEqual(self.client.delete(f"{SESSIONS}/{data['callId']}", headers=HEADERS).status_code, 204)
            finally:
                await browser.close()

        async def stub_pipeline(peer, _agent, _settings, stop, connected, _finish, *,
                                rehearsal=None, capture=None, speech_pool=None):
            @peer.event_handler("connected")
            async def on_connected(_peer):
                connected()
            await peer.connect()
            await stop.wait()

        with patch("service.run_bot", stub_pipeline):
            asyncio.run(negotiate())


class BilingualTests(unittest.IsolatedAsyncioTestCase):
    async def test_chirp_speed_reaches_streaming_request(self):
        data = payload()
        data["agent"]["tts"] = {"provider": "google", "voice": "Kore", "speed": 1.25}
        client = AsyncMock()
        with patch("bot.GoogleTTSService._create_client", return_value=client):
            tts = speech_service(Provision.model_validate(data).agent, SETTINGS, Language.EN_IN)
        self.addAsyncCleanup(tts.cleanup)
        frames = [frame async for frame in tts.run_tts("Hello", "test")]
        self.assertFalse(frames)
        request = await anext(client.streaming_synthesize.call_args.args[0])
        self.assertEqual(request.streaming_config.streaming_audio_config.speaking_rate, 1.25)

    async def test_flux_speed_reaches_request(self):
        data = payload()
        data["agent"]["tts"] = {"provider": "deepgram", "voice": "anjali-sienna", "speed": 0.85}
        tts = speech_service(Provision.model_validate(data).agent, SETTINGS, Language.HI_IN)
        assert isinstance(tts, DeepgramFluxTTS)
        self.addAsyncCleanup(tts.cleanup)
        with patch.object(tts.http, "post") as post:
            post.return_value.__aenter__.return_value.status = 503
            frames = [frame async for frame in tts.run_tts("नमस्ते", "test")]
        self.assertIsInstance(frames[0], ErrorFrame)
        self.assertEqual(post.call_args.kwargs["params"]["speed"], 0.85)
        self.assertEqual(post.call_args.kwargs["params"]["model"], "flux-anjali-hi")

    async def test_voice_settings_reach_provider(self):
        data = payload()
        data["agent"]["tts"]["speed"] = 0.8
        data["agent"]["language"] = "en-hi"
        cartesia = speech_service(Provision.model_validate(data).agent, SETTINGS, Language.EN_IN)
        assert isinstance(cartesia, RehearsalTTS)
        self.addAsyncCleanup(cartesia.cleanup)
        generation = cartesia._settings.generation_config
        assert isinstance(generation, GenerationConfig)
        self.assertEqual(generation.speed, 0.8)
        configured = replace(SETTINGS, elevenlabs_voice_id="private-voice", elevenlabs_key="private-key")
        data["agent"]["tts"] = {"provider": "elevenlabs", "voice": "default",
                                "stability": 0, "similarityBoost": 0.9, "speed": 1.15}
        tts = speech_service(Provision.model_validate(data).agent, configured, Language.EN_IN)
        self.addAsyncCleanup(tts.cleanup)
        assert isinstance(tts, ElevenLabsTTSService)
        self.assertEqual(tts._voice_settings, {"speed": 1.15, "stability": 0, "similarity_boost": 0.9})

    async def test_retry_only_before_speech_and_only_once(self):
        service = campaign_model("fixture", "gemini-3.5-flash-lite", "Hi", "en-hi", "unknown")
        self.addAsyncCleanup(service.cleanup)
        attempts = 0
        spoken = Mock(candidates=[Mock(content=Mock(parts=[Mock(text="Hello", thought=False)]))])

        async def overloaded(_service, _context):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise ServerError(503, {})
            yield spoken
            raise TimeoutError()

        with patch("bot.GoogleLLMService._stream_response", overloaded):
            stream = service._stream_response(Mock())
            self.assertIs(await anext(stream), spoken)
            with self.assertRaises(TimeoutError):
                await anext(stream)
            self.assertEqual(attempts, 2)
            with self.assertRaises(TimeoutError):
                async for _ in service._stream_response(Mock()):
                    pass
            self.assertEqual(attempts, 3)

    async def test_first_text_deadline_covers_connection_and_ignores_metadata(self):
        async def stalled(_service, _context):
            yield Mock(candidates=[])
            await asyncio.Event().wait()

        service = VoiceGoogleLLMService(api_key="fixture")
        self.addAsyncCleanup(service.cleanup)
        service.first_text_timeout = 0.05
        with patch("bot.GoogleLLMService._stream_response", stalled):
            with self.assertRaises(TimeoutError):
                async for _ in service._stream_response(Mock()):
                    pass

    async def test_first_text_deadline_does_not_cut_off_an_active_answer(self):
        async def healthy(_service, _context):
            yield Mock(candidates=[Mock(content=Mock(parts=[Mock(text="Hello", thought=False)]))])
            await asyncio.sleep(0.08)
            yield Mock(candidates=[])

        service = VoiceGoogleLLMService(api_key="fixture")
        self.addAsyncCleanup(service.cleanup)
        service.first_text_timeout = 0.05
        with patch("bot.GoogleLLMService._stream_response", healthy):
            self.assertEqual(len([chunk async for chunk in service._stream_response(Mock())]), 2)

    async def test_resume_cancels_fast_close_and_late_final_releases_turn(self):
        strategy = SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=BILINGUAL_FINAL_PAUSE)
        await strategy.setup(Mock(spec=FrameProcessorSetup, task_manager=TaskManager()))
        self.addAsyncCleanup(strategy.handle_user_turn_stopped)
        self.assertLess(BILINGUAL_VAD_STOP + BILINGUAL_FINAL_PAUSE, 0.95)
        with patch.object(strategy, "report_user_turn_stopped", new_callable=AsyncMock) as stopped:
            await strategy.process_frame(STTMetadataFrame("test", BILINGUAL_TRANSCRIPT_WAIT))
            await strategy.process_frame(VADUserStartedSpeakingFrame())
            await strategy.process_frame(TranscriptionFrame("Back to English.", "fixture", "", finalized=True))
            await strategy.process_frame(VADUserStoppedSpeakingFrame(stop_secs=BILINGUAL_VAD_STOP))
            await strategy.process_frame(VADUserStartedSpeakingFrame())
            await strategy.process_frame(TranscriptionFrame("Are returns guaranteed?", "fixture", ""))
            await strategy.process_frame(VADUserStoppedSpeakingFrame(stop_secs=BILINGUAL_VAD_STOP))
            await asyncio.sleep(BILINGUAL_FINAL_PAUSE + 0.05)
            stopped.assert_not_awaited()
            await strategy.process_frame(TranscriptionFinalizedFrame())
            stopped.assert_awaited_once()

    async def test_speech_sessions_share_only_the_connector(self):
        async with aiohttp.TCPConnector() as pool:
            first = DeepgramFluxTTS("fixture", "first", pool)
            second = DeepgramFluxTTS("fixture", "second", pool)
            try:
                self.assertIsNot(first.http, second.http)
                self.assertIs(first.http.connector, second.http.connector)
                await first.http.close()
                self.assertFalse(second.http.closed)
                self.assertFalse(pool.closed)
            finally:
                await first.http.close()
                await second.http.close()
        self.assertTrue(pool.closed)

    async def test_partial_audio_is_never_replayed(self):
        service = RehearsalTTS(api_key="fixture", settings=RehearsalTTS.Settings(voice="fixture"))

        async def synthesize(_service, text, context_id):
            yield TTSAudioRawFrame(b"12", 24000, 1)
            yield ErrorFrame(error="Unknown error occurred: timeout")

        try:
            with patch("bot.CartesiaHttpTTSService.run_tts", synthesize):
                frames = [type(frame) async for frame in service.run_tts("Hello", "fixture")]
            self.assertEqual(frames, [TTSAudioRawFrame, ErrorFrame])
        finally:
            await service.http.close()

    async def test_recoverable_provider_error_keeps_call_open(self):
        provider = FrameProcessor()
        frame = ErrorFrame("Provider connection timed out", processor=provider, category=ErrorCategory.CONNECTIVITY)
        self.assertFalse(provider_error_ends_call(frame))
        await provider.set_usable(False)
        self.assertTrue(provider_error_ends_call(frame))

    async def test_http_synthesis_retries_only_transient_errors(self):
        service = RehearsalTTS(api_key="fixture", settings=RehearsalTTS.Settings(voice="fixture"))
        try:
            for message, expected in [
                ("Unknown error occurred: ", TTSAudioRawFrame),
                ("Cartesia API error (status 401): unauthorized", ErrorFrame),
            ]:
                attempts = 0

                async def synthesize(_service, text, context_id):
                    nonlocal attempts
                    attempts += 1
                    if attempts == 1:
                        yield ErrorFrame(error=message)
                    else:
                        yield TTSAudioRawFrame(b"\x00\x00", 24000, 1)

                with patch("bot.CartesiaHttpTTSService.run_tts", synthesize):
                    frames = [frame async for frame in service.run_tts("Hello", "fixture")]
                self.assertEqual(len(frames), 1)
                self.assertIsInstance(frames[0], expected)
                self.assertEqual(attempts, 2 if expected is TTSAudioRawFrame else 1)
                if isinstance(frames[0], ErrorFrame):
                    self.assertEqual(frames[0].category, ErrorCategory.AUTHENTICATION)
        finally:
            await service.http.close()

    async def test_streamed_acronym_does_not_switch_hinglish_to_english(self):
        phrase = FirstPhrase()
        locale = BilingualSpeech(Language.HI_IN, provider="google", voice="Zephyr")
        with patch.object(phrase, "push_frame", side_effect=locale.process_frame), \
             patch.object(locale, "push_frame", new_callable=AsyncMock) as push:
            for frame in (LLMFullResponseStartFrame(), LLMTextFrame("SIP"), LLMTextFrame(" में ऐसा नहीं है।"),
                          LLMFullResponseStartFrame(), LLMTextFrame("It stays invested."),
                          LLMFullResponseStartFrame(), LLMTextFrame("Paytm पर देख सकते हैं।")):
                await phrase.process_frame(frame, FrameDirection.DOWNSTREAM)
        voices = [c.args[0].delta.voice for c in push.await_args_list if isinstance(c.args[0], TTSUpdateSettingsFrame)]
        self.assertEqual(voices, ["en-IN-Chirp3-HD-Zephyr", "hi-IN-Chirp3-HD-Zephyr"])

    async def test_tts_switch_is_queued_before_speech(self):
        processor = BilingualSpeech(Language.EN_IN)
        with patch.object(processor, "push_frame", new_callable=AsyncMock) as push:
            for phrase in ("हाँ, SIP समझाती हूँ।", "Of course. A SIP is recurring."):
                await processor.process_frame(LLMFullResponseStartFrame(), FrameDirection.DOWNSTREAM)
                await processor.process_frame(LLMTextFrame(phrase), FrameDirection.DOWNSTREAM)
            sent = [call.args[0] for call in push.await_args_list]
        languages = []
        for frame in sent:
            if isinstance(frame, TTSUpdateSettingsFrame):
                assert frame.delta is not None
                languages.append(frame.delta.language)
        self.assertEqual(languages, [Language.HI_IN, Language.EN_IN])
        self.assertIsInstance(sent[1], TTSUpdateSettingsFrame)
        self.assertIsInstance(sent[2], LLMTextFrame)
        self.assertIsInstance(sent[4], TTSUpdateSettingsFrame)
        self.assertIsInstance(sent[5], LLMTextFrame)

    def test_provider_receives_multilingual_language(self):
        stt = DeepgramSTTService(api_key="fixture",
                                 settings=DeepgramSTTService.Settings(model="nova-3", language="multi"))
        self.assertEqual(stt._build_connect_kwargs()["language"], "multi")

    async def test_deepgram_switches_voice_before_speech(self):
        switch = BilingualSpeech(Language.EN_IN, ("flux-anjali-hi", "flux-sienna-en"))
        with patch.object(switch, "push_frame", new_callable=AsyncMock) as push:
            for phrase in ("हाँ, SIP समझाती हूँ।", "A SIP is recurring."):
                await switch.process_frame(LLMFullResponseStartFrame(), FrameDirection.DOWNSTREAM)
                await switch.process_frame(LLMTextFrame(phrase), FrameDirection.DOWNSTREAM)
        sent = [call.args[0] for call in push.await_args_list]
        models = [frame.delta.voice for frame in sent
                  if isinstance(frame, TTSUpdateSettingsFrame) and frame.delta is not None]
        self.assertEqual(models, ["flux-anjali-hi", "flux-sienna-en"])
        self.assertIsInstance(sent[2], LLMTextFrame)
        self.assertIsInstance(sent[5], LLMTextFrame)


class CallbackTests(unittest.IsolatedAsyncioTestCase):
    async def test_idle_timeout_arms_on_connect_and_resets_for_user_turns(self):
        data = payload()
        del data["agent"]["firstMessage"]
        data["agent"]["idleTimeoutSeconds"] = 23
        agent = Provision.model_validate(data).agent
        finish, user, transport, runner = Mock(), Mock(), Mock(), AsyncMock()
        handlers = {}
        user.event_handler = transport.event_handler = lambda name: lambda fn: handlers.setdefault(name, fn)

        async def simulate_turn():
            await handlers["on_client_connected"](transport, Mock())
            schedule.assert_called_once_with(23, finish, "Idle timeout")
            await handlers["on_user_turn_started"](user, Mock())
            schedule.return_value.cancel.assert_called_once()
            finish.assert_not_called()
            await handlers["on_user_turn_idle"](user)
            finish.assert_called_once_with("Idle timeout")

        runner.run.side_effect = simulate_turn
        with (
            patch("bot.SmallWebRTCTransport", return_value=transport),
            patch("bot.LLMContextAggregatorPair", return_value=(user, Mock())) as pair,
            patch("bot.WorkerRunner", return_value=runner), patch("bot.PipelineWorker"),
            patch("bot.Pipeline"), patch("bot.campaign_model"), patch("bot.speech_service"),
            patch("bot.SileroVADAnalyzer"), patch("bot.get_running_loop") as loop,
        ):
            schedule = loop.return_value.call_later
            await run_bot(Mock(), agent, SETTINGS, asyncio.Event(), lambda: True, finish)
            self.assertEqual(pair.call_args.kwargs["user_params"].user_idle_timeout, 23)

    async def test_connected_idle_call_completes_once(self):
        async def idle(_peer, _agent, _settings, _stop, connected, finish, **kwargs):
            connected()
            finish("Idle timeout")
            finish("Peer disconnected")

        sessions = Sessions(SETTINGS, AsyncMock())
        session = Session(Provision.model_validate(payload()))
        with patch("service.run_bot", idle), patch.object(sessions, "queue_event") as events:
            await sessions.run(session, AsyncMock())
        self.assertEqual([c.args[1:] for c in events.call_args_list], [("connected",), ("completed", "Idle timeout")])

    async def test_stalled_peer_cleanup_is_bounded(self):
        cancelled = asyncio.Event()

        async def stall():
            try:
                await asyncio.Future()
            finally:
                cancelled.set()

        peer = AsyncMock()
        peer.disconnect.side_effect = stall
        with patch("service.PEER_CLOSE_SECONDS", 0.02):
            await asyncio.wait_for(disconnect_peer(peer), timeout=1)
        self.assertTrue(cancelled.is_set())

    async def test_shutdown_drains_late_artifacts_before_closing_client(self):
        delivered = []

        async def send(request):
            await asyncio.sleep(0.02)
            delivered.append(json.loads(request.content)["type"])
            return httpx.Response(200)

        async with httpx.AsyncClient(transport=httpx.MockTransport(send)) as client:
            sessions = Sessions(SETTINGS, client)
            session = Session(Provision.model_validate({**payload(), "transcriptOnly": True}))
            sessions.records[session.provision.callId] = session
            sessions.connected(session)

            async def capture_on_stop():
                await session.stop.wait()
                capture = CallCapture(record_audio=False)
                capture.append_turn("agent", "Goodbye")
                await sessions.publish_artifacts(session, capture, None)

            sessions.spawn(capture_on_stop())
            await sessions.shutdown()
            self.assertEqual(delivered, ["connected", "cancelled", "artifacts"])
            self.assertFalse(sessions.tasks)

    async def test_shutdown_checkpoints_queued_events_even_during_retry(self):
        waiting = asyncio.Event()

        async def stalled(request):
            waiting.set()
            return await asyncio.Future[httpx.Response]()

        async with httpx.AsyncClient(transport=httpx.MockTransport(stalled)) as client:
            sessions = Sessions(SETTINGS, client)
            sessions.outbox = AsyncMock(spec=Outbox)
            session = Session(Provision.model_validate(payload()))
            sessions.records[session.provision.callId] = session
            sessions.connected(session)
            await asyncio.wait_for(waiting.wait(), 1)
            await sessions.shutdown(grace_seconds=0.02)
            events = [json.loads(call.args[0]) for call in sessions.outbox.defer.await_args_list]
            self.assertCountEqual([event["type"] for event in events], ["connected", "cancelled"])
            self.assertEqual(len({event["id"] for event in events}), 2)
            self.assertFalse(sessions.tasks)

    async def test_shutdown_skips_events_already_checkpointed_on_retry(self):
        saved = asyncio.Event()

        async def defer(body):
            saved.set()
            return json.loads(body)["id"]

        response = httpx.Response(503, headers={"retry-after": "120"})
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: response)) as client:
            sessions = Sessions(SETTINGS, client)
            sessions.outbox = AsyncMock(spec=Outbox)
            sessions.outbox.defer.side_effect = defer
            session = Session(Provision.model_validate(payload()))
            sessions.finish(session, "completed", "Test finished")
            await asyncio.wait_for(saved.wait(), 1)
            await sessions.shutdown(grace_seconds=0.02)
            sessions.outbox.defer.assert_awaited_once()
            self.assertFalse(sessions.tasks)

    async def test_interrupted_recording_upload_preserves_transcript(self):
        uploading = asyncio.Event()
        capture = CallCapture()
        capture.append_turn("agent", "Goodbye")
        capture.append_audio(b"\x00" * 8)

        async def stall(*args):
            uploading.set()
            await asyncio.Future()

        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200))) as client:
            sessions = Sessions(SETTINGS, client)
            sessions.outbox = AsyncMock(spec=Outbox)
            session = Session(Provision.model_validate({**payload(), "capture": True}))
            with patch("service.upload_recording", stall):
                sessions.spawn(sessions.publish_artifacts(session, capture, "private"))
                await asyncio.wait_for(uploading.wait(), 1)
                self.assertFalse(capture.pcm)
                await sessions.shutdown(grace_seconds=0.02)
            sessions.outbox.defer.assert_awaited_once()
            event = json.loads(sessions.outbox.defer.await_args.args[0])
            self.assertEqual(event["transcript"][0]["text"], "Goodbye")
            self.assertTrue(event["recordingFailed"])
            self.assertNotIn("recordingObjectKey", event)
            self.assertFalse(sessions.tasks)

    async def test_unexpected_callback_error_does_not_block_terminal_event(self):
        events = []

        def fail_first(request):
            events.append(json.loads(request.content)["type"])
            if len(events) == 1:
                raise RuntimeError("unexpected failure")
            return httpx.Response(200)

        async with httpx.AsyncClient(transport=httpx.MockTransport(fail_first)) as client:
            sessions = Sessions(SETTINGS, client)
            session = Session(Provision.model_validate(payload()))
            sessions.connected(session)
            sessions.finish(session, "completed", "Operator ended the call")
            assert session.delivery is not None
            await session.delivery
            self.assertEqual(events, ["connected", "completed"])

    async def test_restart_recovers_only_unacknowledged_events(self):
        objects = {}

        def storage(request):
            if request.method == "POST":
                objects[request.url.params["name"]] = request.content
                return httpx.Response(200)
            if "prefix" in request.url.params:
                prefix = request.url.params["prefix"]
                return httpx.Response(200, json={"items": [{"name": n} for n in objects if n.startswith(prefix)]})
            return httpx.Response(200, content=objects[request.url.path.split("/o/")[1]])

        with patch("outbox.storage_headers", AsyncMock(return_value={})):
            async with httpx.AsyncClient(transport=httpx.MockTransport(storage)) as client:
                first = Outbox(client, "private", "test-secret", SETTINGS.callback)
                body = json.dumps({"id": str(uuid4()), "sample": "private speech"}).encode()
                key = await first.defer(body)
                assert key
                self.assertNotIn(b"private speech", objects[key])
                restarted = Outbox(client, "private", "test-secret", SETTINGS.callback)
                self.assertEqual([pair async for pair in restarted.pending()], [(key, body)])
                await restarted.ack(key)
                self.assertEqual([pair async for pair in restarted.pending()], [])

    async def test_disconnect_error_does_not_drop_artifacts(self):
        async def run(*args, **kwargs):
            kwargs["capture"].append_turn("agent", "Test")
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200))) as client:
            sessions = Sessions(replace(SETTINGS, recordings_bucket="private"), client)
            session = Session(Provision.model_validate({**payload(), "capture": True}))
            sessions.connected(session)
            peer = AsyncMock()
            peer.disconnect.side_effect = RuntimeError("closed")
            with patch("service.run_bot", run), patch.object(sessions, "queue_event") as events:
                await sessions.run(session, peer)
            self.assertTrue(events.call_args.kwargs["artifacts"]["recordingFailed"])
            self.assertEqual(events.call_args.kwargs["artifacts"]["transcript"][0]["text"], "Test")
            if session.delivery:
                await session.delivery

    async def test_artifacts_are_published_after_the_terminal_event(self):
        events = []

        def handler(request):
            events.append(json.loads(request.content))
            return httpx.Response(200)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            sessions = Sessions(SETTINGS, client)
            session = Session(Provision.model_validate({**payload(), "capture": True}))
            sessions.connected(session)
            sessions.finish(session, "completed", "Operator ended the call")
            capture = CallCapture()
            capture.append_turn("caller", "Can you switch to English?")
            capture.append_audio(b"\x00" * 8)
            with patch("service.upload_recording", new_callable=AsyncMock) as upload:
                await sessions.publish_artifacts(session, capture, "private-test-recordings")
                assert session.delivery is not None
                await session.delivery
                assert upload.await_args is not None
                self.assertTrue(upload.await_args.args[-1].startswith(b"RIFF"))
            self.assertEqual([event["type"] for event in events], ["connected", "completed", "artifacts"])
            self.assertEqual(events[-1]["recordingObjectKey"], recording_key(session.provision.callId))
            self.assertEqual(events[-1]["transcript"][0]["speaker"], "caller")

    async def test_retry_signatures_and_terminal_state(self):
        attempts = []

        def handler(request):
            stamp = request.headers["x-pai-timestamp"].encode()
            signature = hmac.new(
                SETTINGS.webhook_secret.encode(), stamp + b"." + request.content, hashlib.sha256,
            ).hexdigest()
            self.assertEqual(request.headers["x-pai-signature"], "sha256=" + signature)
            self.assertEqual(str(request.url), SETTINGS.callback)
            attempts.append(json.loads(request.content))
            return httpx.Response(429 if len(attempts) == 1 else 200, headers={"retry-after": "0"})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            sessions = Sessions(SETTINGS, client)
            session = Session(Provision.model_validate(payload()))
            self.assertTrue(sessions.connected(session))
            sessions.finish(session, "completed", "Operator ended the call")
            sessions.finish(session, "failed", "Late failure")
            self.assertFalse(sessions.connected(session))
            assert session.delivery is not None
            await session.delivery
            self.assertEqual([event["type"] for event in attempts], ["connected", "connected", "completed"])
            self.assertEqual(attempts[0], attempts[1])
            self.assertIn("durationSeconds", attempts[2])

    async def test_unused_session_expires(self):
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200))) as client:
            sessions = Sessions(SETTINGS, client)
            session = Session(Provision.model_validate(payload()), deadline=monotonic() - 1)
            call_id = session.provision.callId
            sessions.records[call_id] = session
            sessions.expire_due()
            self.assertTrue(session.terminal)
            self.assertTrue(session.stop.is_set())
            self.assertNotIn(call_id, sessions.records)
            self.assertIn(call_id, sessions.ended)
            assert session.delivery is not None
            await session.delivery
            with patch("service.monotonic", return_value=sessions.ended[call_id].deadline):
                sessions.expire_due()
            self.assertNotIn(call_id, sessions.ended)
