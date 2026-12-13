"""Recover transiently rejected callbacks with the original event ID.

Use only the private bucket's existing create/read permissions. Each encrypted
payload is bound to the callback origin and object name. One immutable receipt
marks a successful replay without overwriting an object.
"""
import hashlib
import hmac
import json
import os
from datetime import UTC, datetime, timedelta
from urllib.parse import quote
from uuid import UUID

import httpx
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from loguru import logger

from recordings import storage_headers


class Outbox:
    def __init__(self, client: httpx.AsyncClient, bucket: str, secret: str, callback: str):
        self.client = client
        self.bucket = bucket
        self.base = f"https://storage.googleapis.com/storage/v1/b/{bucket}/o"
        self.cipher = AESGCM(hmac.digest(secret.encode(), ("pai-retry-v1:" + callback).encode(), hashlib.sha256))

    async def put(self, key: str, content: bytes):
        response = await self.client.post(
            f"https://storage.googleapis.com/upload/storage/v1/b/{self.bucket}/o",
            params={"name": key, "uploadType": "media", "ifGenerationMatch": 0},
            headers={**await storage_headers(self.client), "Content-Type": "application/octet-stream"},
            content=content,
        )
        if response.status_code != 412:
            response.raise_for_status()

    async def defer(self, body: bytes) -> str | None:
        try:
            event_id = UUID(json.loads(body)["id"])
            key = f"callback-retries/{datetime.now(UTC):%Y%m%d}/{event_id}"
            nonce = os.urandom(12)
            await self.put(key, nonce + self.cipher.encrypt(nonce, body, key.encode()))
            return key
        except Exception as error:
            logger.warning("Callback checkpoint failed ({})", type(error).__name__)
            return None

    async def ack(self, key: str):
        try:
            await self.put(key + ".done", b"1")
        except Exception as error:
            logger.warning("Callback receipt unavailable ({})", type(error).__name__)

    async def pending(self):
        now = datetime.now(UTC)
        for day in (now - timedelta(days=1), now):
            names = set()
            params = {"prefix": f"callback-retries/{day:%Y%m%d}/", "fields": "nextPageToken,items(name)"}
            while True:
                result = await self.client.get(self.base, params=params, headers=await storage_headers(self.client))
                result.raise_for_status()
                page = result.json()
                names.update(item["name"] for item in page.get("items", []))
                if not page.get("nextPageToken"):
                    break
                params["pageToken"] = page["nextPageToken"]
            for key in sorted(names):
                if key.endswith(".done") or key + ".done" in names:
                    continue
                try:
                    UUID(key.split("/")[-1])
                    response = await self.client.get(self.base + "/" + quote(key, safe=""),
                                                     params={"alt": "media"}, headers=await storage_headers(self.client))
                    response.raise_for_status()
                    data = response.content
                    body = self.cipher.decrypt(data[:12], data[12:], key.encode())
                except Exception as error:
                    logger.warning("Unreadable callback checkpoint ({})", type(error).__name__)
                    continue
                yield key, body
