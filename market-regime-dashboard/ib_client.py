"""Thin, queue-based Interactive Brokers TWS API wrapper.

All IB callbacks execute on the ibapi reader thread.  They never touch Tk or
the dashboard's bar/model state directly; they only append immutable events to
a thread-safe ``queue.Queue``.  The Tk main thread drains that queue.
"""

from __future__ import annotations

from datetime import datetime
import queue
import threading

from ibapi.client import EClient
from ibapi.contract import Contract
from ibapi.wrapper import EWrapper

# Real-time tick types and their delayed-data equivalents.
TICK_BID, TICK_ASK, TICK_LAST = 1, 2, 4
TICK_DELAYED_BID, TICK_DELAYED_ASK, TICK_DELAYED_LAST = 66, 67, 68

# Informational messages that are not errors worth reporting.
QUIET_ERROR_CODES = frozenset({2104, 2106, 2158, 2176})

# "Not subscribed, displaying delayed data" family.  These are notices, not
# fatal errors, and are shown in the footer so the user knows why ticks look
# delayed or why a real-time request produced no data.
DELAYED_NOTICE_CODES = frozenset({10167, 10168, 10169, 10170})


def create_stock_contract(symbol: str) -> Contract:
    """Create a US stock SMART-routed contract."""
    contract = Contract()
    contract.symbol = symbol.strip().upper()
    contract.secType = "STK"
    contract.exchange = "SMART"
    contract.currency = "USD"
    return contract


def parse_ib_timestamp(value) -> datetime:
    """Parse an IB historical bar date into a local naive datetime.

    Requests use ``formatDate=2`` (Unix seconds), but a few defensive fallbacks
    are included for older/newer TWS variants.
    """
    text = str(value).strip()
    try:
        return datetime.fromtimestamp(float(text))
    except (TypeError, ValueError, OSError, OverflowError):
        pass

    normalized = " ".join(text.split())
    for fmt in (
        "%Y%m%d %H:%M:%S",
        "%Y%m%d %H:%M",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
    ):
        try:
            return datetime.strptime(normalized, fmt)
        except ValueError:
            continue
    return datetime.now()


class IBApp(EWrapper, EClient):
    """IB callback handler that publishes events to a queue.

    Event tuples (always with ``conn_id`` in position 1):

    * ``("connected", conn_id)``
    * ``("disconnected", conn_id, reason)``
    * ``("tick", conn_id, req_id, price, is_delayed)``
    * ``("hist_done", conn_id, req_id)``
    * ``("hist_error", conn_id, req_id, message)``
    * ``("ib_error", conn_id, req_id, message)``
    * ``("ib_notice", conn_id, req_id, code, message)``
    """

    def __init__(self, events: queue.Queue, conn_id: int):
        EClient.__init__(self, self)
        self.events = events
        self.conn_id = int(conn_id)
        self.connected = False

        self.last_price: float | None = None
        self.bid_price: float | None = None
        self.ask_price: float | None = None

        self._hist_lock = threading.Lock()
        self._historical_data: dict[int, list[dict]] = {}
        self._historical_errors: dict[int, str] = {}
        # Request ids we cancelled/discarded.  Late error callbacks for these
        # (e.g. "query cancelled") are suppressed.
        self._discarded_requests: set[int] = set()

    # ------------------------------------------------------------ lifecycle
    def nextValidId(self, orderId: int) -> None:
        self.connected = True
        self.events.put(("connected", self.conn_id))

    def connectionClosed(self) -> None:
        self.connected = False
        self.events.put(
            ("disconnected", self.conn_id, "TWS closed the connection")
        )

    def error(
        self,
        reqId: int,
        errorCode: int,
        errorString: str,
        advancedOrderRejectJson: str = "",
    ) -> None:
        if errorCode in QUIET_ERROR_CODES:
            return
        if errorCode in DELAYED_NOTICE_CODES:
            self.events.put(
                ("ib_notice", self.conn_id, reqId, errorCode, errorString)
            )
            return

        message = f"{errorCode}: {errorString}"
        is_historical = False
        with self._hist_lock:
            if reqId in self._discarded_requests:
                return
            if reqId in self._historical_data:
                self._historical_errors[reqId] = message
                is_historical = True

        if is_historical:
            self.events.put(("hist_error", self.conn_id, reqId, message))
        else:
            self.events.put(("ib_error", self.conn_id, reqId, message))

    # ----------------------------------------------------------- historical
    def request_historical_data(
        self,
        req_id: int,
        contract: Contract,
        duration: str,
        bar_size: str,
        use_rth: bool = True,
    ) -> None:
        """Register a historical request and send it to TWS.

        ``formatDate=2`` asks IB for Unix timestamps, which lets the dashboard
        pre-fill the chart with the calibration bars instead of throwing them
        away after fitting the model.
        """
        with self._hist_lock:
            self._historical_data[req_id] = []
            self._historical_errors.pop(req_id, None)
            self._discarded_requests.discard(req_id)
        self.reqHistoricalData(
            req_id,
            contract,
            "",                 # endDateTime: now
            duration,
            bar_size,
            "TRADES",
            1 if use_rth else 0,
            2,                  # formatDate: Unix timestamp (seconds)
            False,              # keepUpToDate
            [],
        )

    def cancel_historical_data(self, req_id: int) -> None:
        try:
            self.cancelHistoricalData(req_id)
        except Exception:
            pass

    def discard_historical_request(self, req_id: int) -> None:
        """Drop stored bars/errors and suppress late errors for a request id."""
        with self._hist_lock:
            self._historical_data.pop(req_id, None)
            self._historical_errors.pop(req_id, None)
            self._discarded_requests.add(req_id)

    def take_historical(self, req_id: int) -> tuple[list[dict], str | None]:
        """Return (bars, error) for a request and forget the request."""
        with self._hist_lock:
            bars = self._historical_data.pop(req_id, [])
            error = self._historical_errors.pop(req_id, None)
            self._discarded_requests.add(req_id)
        return bars, error

    def historicalData(self, reqId: int, bar) -> None:
        timestamp = parse_ib_timestamp(getattr(bar, "date", ""))
        record = {
            "timestamp": timestamp,
            "open": float(bar.open),
            "high": float(bar.high),
            "low": float(bar.low),
            "close": float(bar.close),
            "volume": float(getattr(bar, "volume", 0.0) or 0.0),
        }
        with self._hist_lock:
            self._historical_data.setdefault(reqId, []).append(record)

    def historicalDataEnd(self, reqId: int, start: str, end: str) -> None:
        self.events.put(("hist_done", self.conn_id, reqId))

    # ---------------------------------------------------------- market data
    def tickPrice(self, reqId: int, tickType: int, price: float, attrib) -> None:
        if price <= 0:
            return

        # The dashboard filters by its current per-session reqId, so late
        # ticks from a cancelled subscription cannot leak into a new stream.
        if tickType in (TICK_LAST, TICK_DELAYED_LAST):
            self.last_price = float(price)
            self.events.put(
                (
                    "tick",
                    self.conn_id,
                    reqId,
                    float(price),
                    tickType == TICK_DELAYED_LAST,
                )
            )
        elif tickType in (TICK_BID, TICK_DELAYED_BID):
            self.bid_price = float(price)
        elif tickType in (TICK_ASK, TICK_DELAYED_ASK):
            self.ask_price = float(price)

    def tickSize(self, reqId: int, tickType: int, size) -> None:
        pass

    def tickString(self, reqId: int, tickType: int, value) -> None:
        pass
