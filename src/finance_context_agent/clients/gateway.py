"""Ключи служебных HTTP-запросов и CA для модельного шлюза."""

from __future__ import annotations

import json
import ssl


def normalize_gateway_key(value: str) -> str:
    """Пробелы по краям допустимы; управляющие символы не должны попасть в HTTP."""
    key = value.strip(" ")
    if any(not 32 <= ord(char) <= 126 for char in key):
        raise ValueError("Gateway API key must be a printable ASCII HTTP header value")
    return key


class GatewayAuth:
    def __init__(self, api_key: str) -> None:
        self._key = normalize_gateway_key(api_key)

    def headers(self) -> dict[str, str]:
        """Новый набор на каждый запрос, без изменения общих заголовков HTTP-клиента."""
        if not self._key:
            return {}
        return {"Authorization": f"Bearer {self._key}", "X-API-Key": self._key}

    def redact(self, text: str) -> str:
        """Шлюз может повторить отправленный ключ в диагностике, включая JSON."""
        if not self._key:
            return text
        escaped = json.dumps(self._key)[1:-1]
        return text.replace(escaped, "[redacted]").replace(self._key, "[redacted]")

    def response_body(self, text: str) -> str:
        # Нормализуем JSON, если шлюз закодировал символы ключа как escape-последовательности.
        if self._key and "\\" in text:
            try:
                decoded = json.dumps(json.loads(text), ensure_ascii=False)
            except (ValueError, RecursionError):
                pass
            else:
                redacted = self.redact(decoded)
                if redacted != decoded:
                    return redacted[:300]
        return self.redact(text)[:300]


def model_tls_context(ca_file: str) -> ssl.SSLContext | None:
    """Без настройки HTTPX использует обычное хранилище CA и настройки окружения."""
    if not ca_file:
        return None
    try:
        return ssl.create_default_context(cafile=ca_file)
    except (OSError, ValueError):
        raise ValueError("TLS_CERT_PATH: не удалось загрузить PEM-файл доверенных CA") from None
