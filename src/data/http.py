"""Network gate, bounded retries and sanitized errors; no secret-bearing logs."""
import json
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

from ..config import ResearchConfig


class AcquisitionError(RuntimeError):
    pass


class NetworkDisabledError(AcquisitionError):
    pass


class ProviderError(AcquisitionError):
    pass


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # Do not forward Authorization to a redirected host.
        return None


def open_request(request, timeout):
    return build_opener(_NoRedirect()).open(request, timeout=timeout)


def retry_delay(value: str | None, fallback: float) -> float:
    if value:
        try:
            return max(0.0, float(value))
        except ValueError:
            try:
                return max(0.0, (parsedate_to_datetime(value) - datetime.now(timezone.utc)).total_seconds())
            except (ValueError, TypeError):
                pass
    return fallback


class HttpClient:
    def __init__(self, config: ResearchConfig, *, sleeper=time.sleep):
        self.config = config
        self.sleep = sleeper

    def get(self, url: str, *, headers: dict | None = None, as_json: bool = True):
        cfg = self.config
        if not cfg.allow_network:
            raise NetworkDisabledError("Network is disabled; supply valid local coverage or enable it explicitly.")
        if cfg.max_retries < 0 or cfg.request_timeout <= 0:
            raise ValueError("Invalid HTTP retry/timeout settings.")
        request = Request(url, headers={"User-Agent": "IntegratedQuantResearch/0.1", **(headers or {})})
        for attempt in range(cfg.max_retries + 1):
            self.sleep(max(0.0, cfg.request_spacing_seconds))
            delay = cfg.retry_backoff_seconds * 2 ** attempt
            try:
                with open_request(request, timeout=cfg.request_timeout) as response:
                    text = response.read().decode("utf-8")
                return json.loads(text) if as_json else text
            except HTTPError as exc:
                status = exc.code
                retryable = status == 429 or 500 <= status < 600
                delay = retry_delay(exc.headers.get("Retry-After") if exc.headers else None, delay)
                exc.close()
                if not retryable or attempt == cfg.max_retries:
                    raise ProviderError(f"Provider HTTP {status}; no coverage recorded.") from None
            except (URLError, TimeoutError, OSError):
                if attempt == cfg.max_retries:
                    raise ProviderError("Provider transport failed; no coverage recorded.") from None
            except (UnicodeError, ValueError):
                raise ProviderError("Provider returned an invalid response; no coverage recorded.") from None
            if delay > cfg.max_backoff_seconds:
                # Never retry sooner than Retry-After merely to satisfy a local cap.
                raise ProviderError("Provider retry delay exceeds configured limit; retry acquisition later.")
            self.sleep(max(0.0, delay))
