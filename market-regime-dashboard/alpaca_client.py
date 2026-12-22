"""Alpaca market-data client (free paper account / IEX feed).

Everything here runs on background threads and publishes events to a
``queue.Queue``; it never touches Tk.  Keys are read from environment
variables or from a local ``.env`` file and are never printed or shown in
the UI.

Events published on the queue:

* ``("alpaca_connected", conn_id, feed)``
* ``("alpaca_connect_failed", conn_id, message)``
* ``("alpaca_disconnected", conn_id, reason)``
* ``("alpaca_hist_done", conn_id, req_id, bars)``
* ``("alpaca_hist_error", conn_id, req_id, message)``
* ``("alpaca_tick", conn_id, req_id, price, source)``
* ``("alpaca_status", conn_id, message)``
* ``("alpaca_reader_stopped", conn_id)``
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import queue
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

from ib_client import parse_ib_timestamp

ALPACA_DATA_BASE = "https://data.alpaca.markets"
ALPACA_PAPER_BASE = "https://paper-api.alpaca.markets"
ALPACA_STREAM_BASE = "wss://stream.data.alpaca.markets"

DEFAULT_FEED = "iex"                 # free tier
# Free-tier Alpaca exposes 1-minute bars (no 5-second REST bars).  A 7-day
# lookback yields ~2000 regular-hours bars in tests, enough for a stable EM
# fit even across weekends/holidays when 300 minutes may be empty.
HISTORY_LOOKBACK_MINUTES = 7 * 24 * 60
POLL_INTERVAL_SECONDS = 1.0
OFF_HOURS_POLL_SECONDS = 3.0      # check the paper clock when no ticks arrive
RECENT_TRADE_GRACE_SECONDS = 120.0  # keep a snapshot trade from being a "tick"
HTTP_TIMEOUT_SECONDS = 20.0
WS_OPEN_TIMEOUT_SECONDS = 15.0


class AlpacaConfigError(RuntimeError):
    """Raised when API keys are missing or incomplete."""


def load_alpaca_credentials(env_file: Path | None = None) -> tuple[str, str]:
    """Load Alpaca key/secret from the environment or the nearest ``.env``.

    Environment variables win over the file.  The values are returned only to
    the caller; nothing is written to the UI or logs.
    """
    key = os.environ.get("ALPACA_API_KEY", "").strip()
    secret = os.environ.get("ALPACA_SECRET_KEY", "").strip()

    if not (key and secret):
        candidates: list[Path] = []
        if env_file is not None:
            candidates.append(Path(env_file))
        candidates.append(Path.cwd() / ".env")
        candidates.append(Path(__file__).resolve().parent / ".env")
        # Also look one level up, in case the app is launched from a parent
        # folder while the package folder owns the .env file.
        candidates.append(Path(__file__).resolve().parent.parent / ".env")
        for candidate in candidates:
            if not candidate.is_file():
                continue
            try:
                text = candidate.read_text(encoding="utf-8-sig", errors="replace")
            except OSError:
                continue
            for raw_line in text.splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                name, value = line.split("=", 1)
                name = name.strip()
                value = value.strip().strip('"').strip("'")
                if name == "ALPACA_API_KEY" and not key:
                    key = value
                elif name == "ALPACA_SECRET_KEY" and not secret:
                    secret = value
            if key and secret:
                break

    if not (key and secret):
        raise AlpacaConfigError(
            "Alpaca API keys not found. Put ALPACA_API_KEY and "
            "ALPACA_SECRET_KEY in market_regime_dashboard\\.env or set "
            "them as environment variables."
        )
    return key, secret


def parse_alpaca_timestamp(value) -> datetime:
    """Parse an Alpaca ISO-8601 UTC timestamp into a local naive datetime."""
    text = str(value or "").strip()
    if text:
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
            if parsed.tzinfo is not None:
                parsed = parsed.astimezone().replace(tzinfo=None)
            return parsed
        except ValueError:
            pass
    return parse_ib_timestamp(text)


def convert_alpaca_bar(raw: dict) -> dict | None:
    """Convert an Alpaca bar dict to the dashboard's standard bar record."""
    if not isinstance(raw, dict):
        return None
    try:
        open_price = float(raw["o"])
        high = float(raw["h"])
        low = float(raw["l"])
        close = float(raw["c"])
        timestamp = parse_alpaca_timestamp(raw.get("t", ""))
        volume = float(raw.get("v", 0.0) or 0.0)
    except (KeyError, TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (open_price, high, low, close)):
        return None
    if close <= 0 or high < low:
        return None
    return {
        "timestamp": timestamp,
        "open": open_price,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume,
    }


class AlpacaClient:
    """REST history + WebSocket trade stream for one Alpaca connection."""

    def __init__(self, events: queue.Queue, conn_id: int, feed: str = DEFAULT_FEED):
        self.events = events
        self.conn_id = int(conn_id)
        self.feed = feed or DEFAULT_FEED
        self.key, self.secret = load_alpaca_credentials()

        self._connection_lock = threading.Lock()
        self._ws = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stream_thread: threading.Thread | None = None
        self._stream_ready = threading.Event()
        self._stream_error: str | None = None
        self._closing = False
        self._subscription: dict | None = None
        self._last_ws_message: float = 0.0
        self._ready_token: int | None = None

    # ------------------------------------------------------------- REST/HTTP
    def _headers(self, auth: bool = True) -> dict[str, str]:
        if not auth:
            return {}
        return {
            "APCA-API-KEY-ID": self.key,
            "APCA-API-SECRET-KEY": self.secret,
            "Accept": "application/json",
        }

    def _get_json(self, url: str, auth: bool = True) -> dict:
        request = urllib.request.Request(url, headers=self._headers(auth))
        try:
            with urllib.request.urlopen(request, timeout=HTTP_TIMEOUT_SECONDS) as response:
                payload = response.read().decode("utf-8", errors="replace")
                return json.loads(payload) if payload else {}
        except urllib.error.HTTPError as exc:
            body = ""
            try:
                body = exc.read().decode("utf-8", errors="replace")[:300]
            except Exception:
                pass
            if exc.code in (401, 403):
                raise RuntimeError(
                    "Alpaca rejected the API keys (check paper vs live keys "
                    f"and market-data permissions). HTTP {exc.code}: {body}"
                ) from exc
            raise RuntimeError(f"Alpaca HTTP {exc.code}: {body or exc.reason}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Could not reach Alpaca: {exc.reason}") from exc

    def verify_connection(self) -> dict:
        """Validate the keys against the paper account endpoint."""
        return self._get_json(f"{ALPACA_PAPER_BASE}/v2/account")

    def fetch_clock(self) -> dict:
        """Return Alpaca's market clock (``is_open``, next open/close, etc.)."""
        try:
            return self._get_json(f"{ALPACA_PAPER_BASE}/v2/clock")
        except Exception:
            return {}

    @staticmethod
    def parse_iso_utc(value) -> datetime | None:
        text = str(value or "").strip()
        if not text:
            return None
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)

    def _fetch_latest_trades_page(self, symbols: list[str]) -> dict:
        params = urllib.parse.urlencode(
            {"symbols": ",".join(symbols), "feed": self.feed}
        )
        url = f"{ALPACA_DATA_BASE}/v2/stocks/trades/latest?{params}"
        try:
            data = self._get_json(url)
        except RuntimeError:
            if self.feed.lower() == "iex":
                raise
            params = urllib.parse.urlencode(
                {"symbols": ",".join(symbols), "feed": "iex"}
            )
            data = self._get_json(f"{ALPACA_DATA_BASE}/v2/stocks/trades/latest?{params}")
        return data.get("trades") if isinstance(data, dict) else {}

    def poll_stream_once(self, symbol: str, state: dict) -> tuple[float, str] | None:
        """Poll Alpaca's latest trade and return ``(price, ts_key)`` for a new print.

        Used only as a fallback when the WebSocket is connected but silent.
        If the WebSocket delivered a message recently, polling is skipped so
        the dashboard is not double-fed.  During regular hours the REST call
        returns the newest print; off-hours Alpaca returns the last regular
        trade, whose timestamp is older than ``RECENT_TRADE_GRACE_SECONDS`` and
        is therefore not emitted.
        """
        if time.monotonic() - self._last_ws_message < 10.0:
            return None
        symbol = symbol.strip().upper()
        if not symbol:
            return None
        trades = self._fetch_latest_trades_page([symbol])
        trade = trades.get(symbol) if isinstance(trades, dict) else None
        if not isinstance(trade, dict) or "p" not in trade:
            return None

        try:
            price = float(trade["p"])
        except (TypeError, ValueError):
            return None
        timestamp = self.parse_iso_utc(trade.get("t", ""))
        if timestamp is None or not math.isfinite(price) or price <= 0:
            return None
        now = datetime.now(timezone.utc)
        age = (now - timestamp).total_seconds()
        if not (-5.0 <= age <= RECENT_TRADE_GRACE_SECONDS):
            return None

        fingerprint = (
            symbol,
            trade.get("t", ""),
            trade.get("i", ""),
            trade.get("x", ""),
            price,
        )
        if fingerprint == state.get("last_event"):
            return None
        state["last_event"] = fingerprint
        return price, str(trade.get("t", ""))

    def fetch_minute_bars(
        self, symbol: str, minutes: int = HISTORY_LOOKBACK_MINUTES, feed: str | None = None
    ) -> list[dict]:
        """Fetch recent 1-minute bars (free-tier Alpaca has no 5s REST bars).

        ``feed=None`` uses the client's current feed.  If a restricted symbol
        rejects a premium feed, the caller can retry with ``"iex"``.
        """
        symbol = symbol.strip().upper()
        if not symbol:
            raise RuntimeError("No symbol supplied for history.")
        use_feed = feed or self.feed
        start = (datetime.now(timezone.utc) - timedelta(minutes=int(minutes))).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
        base = f"{ALPACA_DATA_BASE}/v2/stocks/{urllib.parse.quote(symbol)}/bars"
        page_token: str | None = None
        records: list[dict] = []
        for _ in range(20):                       # safety cap on pagination
            params = {
                "timeframe": "1Min",
                "start": start,
                "limit": 1000,
                "feed": use_feed,
                "adjustment": "raw",
                "sort": "asc",
            }
            if page_token:
                params["page_token"] = page_token
            url = f"{base}?{urllib.parse.urlencode(params)}"
            data = self._get_json(url)
            for raw in data.get("bars") or []:
                converted = convert_alpaca_bar(raw)
                if converted is not None:
                    records.append(converted)
            page_token = data.get("next_page_token")
            if not page_token:
                break
        records.sort(key=lambda record: record["timestamp"])
        return records

    # ------------------------------------------------------------- WebSocket
    def start_trade_stream(
        self, symbol: str, on_tick, on_error=None, on_closed=None,
        ready_token: int | None = None,
    ) -> threading.Thread:
        """Start an asyncio WebSocket loop in a background daemon thread.

        ``on_tick(symbol, price)`` is called on the stream thread and should
        only enqueue an event.  The stream authenticates, subscribes only to
        trades for ``symbol``, and auto-reconnects with backoff until stopped.
        """
        self.stop_trade_stream()
        symbol = symbol.strip().upper()
        if not symbol:
            raise ValueError("symbol is required")

        self._closing = False
        self._stream_error = None
        self._subscription = {"trades": [symbol]}
        self._stream_ready.clear()
        self._ready_token = ready_token

        def runner() -> None:
            self._run_stream_forever(symbol, on_tick, on_error, on_closed)
            self.events.put(("alpaca_reader_stopped", self.conn_id))

        thread = threading.Thread(
            target=runner,
            daemon=True,
            name=f"alpaca-ws-{self.conn_id}",
        )
        self._stream_thread = thread
        thread.start()
        return thread

    def wait_for_stream(self, timeout: float = WS_OPEN_TIMEOUT_SECONDS) -> str | None:
        """Block until the first subscribe succeeds; returns an error or None."""
        self._stream_ready.wait(timeout)
        return self._stream_error

    def _run_stream_forever(self, symbol, on_tick, on_error, on_closed) -> None:
        try:
            asyncio.run(self._stream_loop(symbol, on_tick, on_error, on_closed))
        except Exception as exc:                       # pragma: no cover - safety net
            if not self._closing:
                self._stream_error = f"Alpaca stream error: {exc}"
                self._stream_ready.set()
                if on_error:
                    on_error(self._stream_error)
        finally:
            self._loop = None
            if not self._closing and on_closed:
                on_closed("Alpaca stream ended.")

    async def _stream_loop(self, symbol, on_tick, on_error, on_closed) -> None:
        try:
            import websockets
        except ImportError as exc:
            raise RuntimeError(
                "The 'websockets' package is needed for Alpaca live streaming. "
                "Run: python -m pip install websockets"
            ) from exc

        url = f"{ALPACA_STREAM_BASE}/v2/{self.feed}"
        self._loop = asyncio.get_running_loop()
        backoff = 1.0
        first_attempt = True
        disconnected_once = False

        while not self._closing:
            headers = {
                "APCA-API-KEY-ID": self.key,
                "APCA-API-SECRET-KEY": self.secret,
            }
            try:
                async with websockets.connect(
                    url,
                    additional_headers=headers,
                    open_timeout=WS_OPEN_TIMEOUT_SECONDS,
                    ping_interval=20,
                    ping_timeout=20,
                    close_timeout=5,
                ) as ws:
                    self._ws = ws

                    # First message is the "connected" confirmation; do not
                    # authenticate until it arrives.
                    connected_raw = await asyncio.wait_for(ws.recv(), 10)
                    self._handle_stream_message(
                        connected_raw, stage="connect", on_tick=on_tick
                    )

                    await ws.send(
                        json.dumps(
                            {
                                "action": "auth",
                                "key": self.key,
                                "secret": self.secret,
                            }
                        )
                    )
                    # The auth reply and the (redundant) "already
                    # authenticated" error can arrive together or in either
                    # order, so read until a success/error is seen and the
                    # queue is briefly quiet before subscribing.
                    auth_ok = await self._await_success(ws, "auth", on_tick)
                    if not auth_ok:
                        raise RuntimeError("Alpaca authentication failed.")

                    await ws.send(
                        json.dumps({"action": "subscribe", "trades": [symbol]})
                    )
                    subscribed = await self._await_success(ws, "subscription", on_tick)
                    if not subscribed:
                        raise RuntimeError(
                            "Timed out waiting for Alpaca subscription confirmation."
                        )

                    # Only now is the stream truly ready.
                    first_attempt = False
                    self._stream_error = None
                    self._stream_ready.set()
                    backoff = 1.0
                    self.events.put(
                        (
                            "alpaca_ws_ready",
                            self.conn_id,
                            self._ready_token if self._ready_token is not None else 0,
                        )
                    )

                    self._last_ws_message = time.monotonic()
                    while not self._closing:
                        raw = await ws.recv()
                        self._last_ws_message = time.monotonic()
                        self._handle_stream_message(raw, stage="data", on_tick=on_tick)

            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if self._closing:
                    break
                message = f"Alpaca stream error: {exc}"
                if first_attempt:
                    self._stream_error = message
                    self._stream_ready.set()
                    if on_error:
                        on_error(message)
                    return
                if on_error:
                    on_error(message)
                self.events.put(
                    (
                        "alpaca_status",
                        self.conn_id,
                        f"Stream lost ({exc}); reconnecting in {backoff:.0f}s...",
                    )
                )
            finally:
                self._ws = None

            if self._closing:
                break
            disconnected_once = True
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2.0, 30.0)

    async def _await_success(self, ws, expected_kind: str, on_tick) -> bool:
        """Read stream frames until a success/subscription for ``expected_kind``.

        Handles Alpaca's extra "already authenticated" control frame, which can
        appear before or after the real auth confirmation on some accounts.
        """
        deadline = asyncio.get_running_loop().time() + 10.0
        while True:
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                return False
            try:
                raw = await asyncio.wait_for(ws.recv(), remaining)
            except asyncio.TimeoutError:
                return False
            items = self._parse_stream_items(raw)
            matched = False
            for item in items:
                kind = item.get("T")
                if kind == "error":
                    code = item.get("code", "")
                    msg = item.get("msg", "unknown Alpaca stream error")
                    if code == 403 and "already authenticated" in str(msg):
                        continue
                    raise RuntimeError(f"Alpaca stream error {code}: {msg}")
                if expected_kind == "auth" and kind == "success":
                    matched = True
                elif expected_kind == "subscription" and kind == "subscription":
                    matched = True
                elif "p" in item and kind not in ("b", "q", "u", "error"):
                    self._dispatch_tick(item, on_tick)
            if matched:
                return True

    @staticmethod
    def _parse_stream_items(raw: str) -> list[dict]:
        try:
            payload = json.loads(raw)
        except (TypeError, ValueError):
            return []
        if isinstance(payload, dict):
            return [payload]
        if isinstance(payload, list):
            return [item for item in payload if isinstance(item, dict)]
        return []

    @staticmethod
    def _dispatch_tick(item: dict, on_tick) -> None:
        if "p" not in item:
            return
        price = item.get("p")
        symbol = item.get("S", "")
        try:
            price = float(price)
        except (TypeError, ValueError):
            return
        if price > 0 and math.isfinite(price):
            on_tick(symbol, price)

    def _handle_stream_message(self, raw: str, stage: str, on_tick) -> None:
        for item in self._parse_stream_items(raw):
            kind = item.get("T")
            if kind == "error":
                code = item.get("code", "")
                msg = item.get("msg", "unknown Alpaca stream error")
                if code == 403 and "already authenticated" in str(msg):
                    continue
                # Live-stream errors are reported through the status path by
                # the caller; raising here keeps the state machine honest.
                self.events.put(
                    ("alpaca_status", self.conn_id, f"Alpaca stream error {code}: {msg}")
                )
                return
            if "p" in item and kind not in ("b", "q", "u", "error"):
                self._dispatch_tick(item, on_tick)

    def stop_trade_stream(self) -> None:
        self._closing = True
        loop = self._loop
        ws = self._ws
        if loop is not None and not loop.is_closed():
            try:
                asyncio.run_coroutine_threadsafe(self._close_ws(ws), loop)
            except Exception:
                pass
        thread = self._stream_thread
        if thread is not None and thread is not threading.current_thread():
            try:
                thread.join(timeout=3.0)
            except Exception:
                pass
        self._stream_thread = None
        self._ws = None
        self._loop = None
        self._stream_ready.clear()

    @staticmethod
    async def _close_ws(ws) -> None:
        if ws is None:
            return
        try:
            await ws.close()
        except Exception:
            pass
