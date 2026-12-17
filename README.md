# PAI voice agent service

The service runs a Deepgram, Gemini, and Cartesia cascade for browser test calls launched by PAI. It implements the [PAI voice contract v1](../../web/docs/voice-service-v1.md).

## Local startup

1. From `server`, run `uv sync --locked`.
2. Set the variables in `.env.example` in the existing ignored `.env`. Give PAI the same `VOICE_SERVICE_TOKEN` and `VOICE_WEBHOOK_SECRET` and set its `VOICE_SERVICE_URL` to `VOICE_PUBLIC_ORIGIN`. Set `PAI_ORIGIN` to PAI's `BETTER_AUTH_URL` origin.
3. Run `uv run uvicorn service:create_app --factory --loop service:selector_loop --host 127.0.0.1 --port 7860`.

For synthetic localhost tests set `LOCAL_CALL_RECORDINGS=1` with both origins on loopback. Opted-in recordings persist in ignored `server/var/recordings` until manually deleted. Cloud Run rejects local storage and uses the configured private bucket. Select **Recording and transcript** before a test.

Gemini speech uses the server Google API key. Google Chirp 3 HD uses Application Default Credentials with Cloud Text-to-Speech enabled. Set `GOOGLE_CLOUD_TTS=1` to offer Chirp locally or `0` to disable on Cloud Run.
4. In PAI, create an agent using the advertised presets and save the draft. Test the draft in the browser and check the result in **Calls**.

On Windows, the selector event loop keeps Deepgram's streaming WebSocket responsive. The `default` voice preset resolves to the service's `CARTESIA_VOICE_ID`. Raw provider credentials stay server-side. This service uses one worker with in-memory sessions. Restarting it discards session credentials. A session can negotiate one audio connection and runs for up to ten minutes.

## Voice controls

The v1 presets endpoint advertises `controls: true`. Send `agent.idleTimeoutSeconds` as an integer from 5 to 600 (default 300). The timer counts silence when the caller should speak, including the first turn in caller-first sessions. The ten-minute session limit still applies.

| Provider | Optional `agent.tts.speed` |
| --- | --- |
| Google Chirp 3 HD | 0.25–2.0 |
| Deepgram Flux | 0.5–1.5 in steps of 0.05 |
| Cartesia | 0.6–1.5 |
| ElevenLabs | 0.7–1.2 |
| Gemini TTS | Omit |

Normal speed is 1.0. To offer ElevenLabs Flash v2.5, configure both `ELEVENLABS_API_KEY` and `ELEVENLABS_VOICE_ID` on the voice service. The dashboard selects `provider: "elevenlabs"` with `voice: "default"`. Only that provider accepts `tts.stability` and `tts.similarityBoost`, each from 0 to 1 with defaults of 0.5 and 0.75. The catalog does not probe provider credits or availability.

## Cloud Run deployment

Build the image with `server/` as the Docker context. The container listens on Cloud Run's `PORT`. Create the first revision with a dedicated runtime service account, a maximum of one instance, and CPU allocated outside requests so the WebRTC pipeline can continue after signaling returns.

- Set `PAI_ORIGIN` to the canonical Vercel production origin and `VOICE_PUBLIC_ORIGIN` to the HTTPS service origin the browser will reach. Include no trailing slash.
- Set `CARTESIA_VOICE_ID` and optionally override `DEEPGRAM_MODEL` or `GEMINI_MODEL`. Reference Secret Manager versions for `DEEPGRAM_API_KEY`, `GOOGLE_API_KEY`, `CARTESIA_API_KEY`, `VOICE_SERVICE_TOKEN`, and `VOICE_WEBHOOK_SECRET`.
- Cloud Run handles HTTPS signaling. Set a reachable TLS TURN endpoint in `TURN_URL` and store `TURN_USERNAME` and `TURN_CREDENTIAL` in Secret Manager. Keep these relay credentials on the voice service. The service rejects hosted test sessions until a relay is configured. A hosted test should verify that the relay actually carries audio.
- For Cloudflare Realtime TURN, set `CLOUDFLARE_TURN_KEY_ID` and reference a Secret Manager version for `CLOUDFLARE_TURN_KEY_SECRET` instead. PAI sends the browser short-lived credentials for TLS on port 443. The Cloudflare key stays on the voice service.
- Set `VOICE_SERVICE_URL`, `VOICE_SERVICE_TOKEN`, and `VOICE_WEBHOOK_SECRET` on Vercel after the hosted relay and origins are ready. Use the same production token and signing secret on both services.

Connect the private voice repository to Cloud Build, select pushes to `main`, and select the root `cloudbuild.yaml`. The config builds a unique image and updates the existing service without replacing its environment or secret settings. Give the trigger identity Artifact Registry Writer on the image repository, Cloud Run Developer on this service, Service Account User on the runtime identity, and Logs Writer. The default build substitutions target Mumbai, the `pai-voice` registry, and the `pai-voice-agent` service.

## Verification

Run `uv run ruff check .` and `uv run python -m unittest -v` from `server`. These checks exercise the local API and lifecycle without provider credentials. A browser call uses your configured providers.

### Meera prompt evaluations

From `server`, run `uv run python evaluate_meera.py` with `GOOGLE_API_KEY` configured in `.env`. The runner uses `GEMINI_MODEL` from that environment and the web app's Meera template by default. Use `--prompt path/to/prompt.md` to test a specific prompt, or `--scenario language_switch --verbose` to inspect the English–Hinglish–English conversation.

The [scripted scenarios](server/evals/meera.yaml) use synthetic caller turns and the same Gemini setup and lead context as a browser rehearsal. A failed assertion exits with a nonzero status and prints the synthetic conversation. The runner retries once after a pipeline error and reports a persistent error separately from a failed assertion. These checks cover product answers, lead context, language switching, a sample of casual Hinglish vocabulary, and guardrails. Use a browser rehearsal to listen for pronunciation and check interruption timing.

### Measuring voice latency

Use the same agent revision, language, model, voice and synthetic caller for comparisons. Start with an English question, ask for Hindi, then interrupt in English with a follow-up. Check that the previous audio stops and that the answer addresses the entire follow-up. Count extra caller turns in the transcript, timeouts and missing replies separately.

Filter the voice service logs for `voice_turn_to_audio_ms=`. The timer starts when Pipecat closes the caller's turn and stops at the first nonempty synthesized audio frame. The opening has its own `voice_opening_to_audio_ms` timer. The timing lines contain only durations.

| Field | What it measures |
| --- | --- |
| `speech_end_to_turn_ms` | Estimated silence from the end of detected speech to turn closure, including the VAD stop window |
| `turn_to_text_ms` | Wait for the first speakable Gemini text |
| `text_to_request_ms` | Time until the first synthesis request |
| `request_to_audio_ms` | Synthesis request to first audio frame |

Missing stages are omitted. Interrupted turns without audio do not contribute a latency sample. Compare distributions across several calls and measure browser playback separately to include the relay, network, jitter buffer and device.
