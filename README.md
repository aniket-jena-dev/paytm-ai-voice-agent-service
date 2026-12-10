# PAI voice agent service

The service runs a Deepgram, Gemini, and Cartesia cascade for browser test calls launched by PAI. It implements the [PAI voice contract v1](../../web/docs/voice-service-v1.md).

## Local startup

1. From `server`, run `uv sync --locked`.
2. Set the variables in `.env.example` in the existing ignored `.env`. Give PAI the same `VOICE_SERVICE_TOKEN` and `VOICE_WEBHOOK_SECRET` and set its `VOICE_SERVICE_URL` to `VOICE_PUBLIC_ORIGIN`. Set `PAI_ORIGIN` to PAI's `BETTER_AUTH_URL` origin.
3. Run `uv run uvicorn service:create_app --factory --loop service:selector_loop --host 127.0.0.1 --port 7860`.
4. In PAI, create an agent using the advertised presets and save the draft. Test the draft in the browser and check the result in **Calls**.

On Windows, the selector event loop keeps Deepgram's streaming WebSocket responsive. The `default` voice preset resolves to the service's `CARTESIA_VOICE_ID`. Raw provider credentials stay server-side. This service uses one worker with in-memory sessions. Restarting it discards session credentials. A session can negotiate one audio connection and runs for up to ten minutes.

## Verification

Run `uv run ruff check .` and `uv run python -m unittest -v` from `server`. These checks exercise the local API and lifecycle without provider credentials. A browser call uses your configured providers.

### Meera prompt evaluations

From `server`, run `uv run python evaluate_meera.py` with `GOOGLE_API_KEY` configured in `.env`. The runner uses `GEMINI_MODEL` from that environment and the web app's Meera template by default. Use `--prompt path/to/prompt.md` to test a specific prompt, or `--scenario language_switch --verbose` to inspect the English–Hinglish–English conversation.

The [scripted scenarios](server/evals/meera.yaml) use synthetic caller turns and the same Gemini setup and lead context as a browser rehearsal. A failed assertion exits with a nonzero status and prints the synthetic conversation. The runner retries once after a pipeline error and reports a persistent error separately from a failed assertion. These checks cover product answers, lead context, language switching, a sample of casual Hinglish vocabulary, and guardrails. Use a browser rehearsal to listen for pronunciation and check interruption timing.
