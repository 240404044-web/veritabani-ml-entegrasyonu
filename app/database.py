"""PostgreSQL ve Redis bağlantı yönetimi."""

from contextlib import contextmanager
from typing import Iterator, Optional
import json
import logging

import psycopg
from psycopg.rows import dict_row
import redis

from app.config import settings

logger = logging.getLogger(__name__)


@contextmanager
def get_db_connection() -> Iterator[psycopg.Connection]:
    """PostgreSQL bağlantısı açar ve işlem sonunda kapatır."""
    conn = psycopg.connect(settings.database_url, row_factory=dict_row)
    try:
        yield conn
    finally:
        conn.close()


class CacheClient:
    """Redis önbellek katmanı (erişilemediğinde güvenli geri dönüşlü)."""

    def __init__(self, redis_url: str) -> None:
        self._redis_url = redis_url
        self._client: Optional[redis.Redis] = None

    def _get_client(self) -> Optional[redis.Redis]:
        if self._client is None:
            try:
                self._client = redis.from_url(
                    self._redis_url,
                    decode_responses=True,
                    socket_connect_timeout=1.5,
                    socket_timeout=1.5,
                )
            except Exception as exc:
                logger.warning("Redis istemcisi oluşturulamadı: %s", exc)
                return None
        return self._client

    def ping(self) -> bool:
        """Redis servisinin erişilebilirliğini kontrol eder."""
        client = self._get_client()
        if client is None:
            return False
        try:
            return bool(client.ping())
        except Exception:
            return False

    def get_json(self, key: str) -> Optional[dict]:
        """Önbellekten JSON verisi okur."""
        client = self._get_client()
        if client is None:
            return None
        try:
            raw = client.get(key)
            return json.loads(raw) if raw else None
        except Exception as exc:
            logger.debug("Redis okuma hatası (%s): %s", key, exc)
            return None

    def set_json(self, key: str, value: dict, ttl_seconds: int) -> None:
        """JSON verisini TTL süresiyle önbelleğe yazar."""
        client = self._get_client()
        if client is None:
            return
        try:
            client.setex(key, ttl_seconds, json.dumps(value, default=str))
        except Exception as exc:
            logger.debug("Redis yazma hatası (%s): %s", key, exc)

    def invalidate_prefix(self, prefix: str) -> None:
        """Belirli ön eke sahip önbellek anahtarlarını temizler."""
        client = self._get_client()
        if client is None:
            return
        try:
            keys = list(client.scan_iter(match=f"{prefix}*"))
            if keys:
                client.delete(*keys)
        except Exception as exc:
            logger.debug("Redis temizleme hatası (%s): %s", prefix, exc)


cache = CacheClient(settings.redis_url)
