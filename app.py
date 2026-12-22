"""Live market regime dashboard - Tkinter + matplotlib front end.

Threading model
---------------
* One daemon thread runs the ibapi reader loop.
* IB callbacks only put events on ``self.events`` (a queue.Queue).
* The Tk main thread drains the queue, aggregates bars, keeps the model state,
  and updates the UI/chart.  Tkinter is never touched from another thread.
* No network or history request blocks the Tk main thread.  Connection and
  historical-data timeouts are handled with ``root.after`` timers.
"""

from __future__ import annotations

import ctypes
import math
import queue
import sys
import threading
import tkinter as tk
from datetime import datetime
from tkinter import font as tkfont
from tkinter import messagebox, ttk

import matplotlib

matplotlib.use("TkAgg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

from alpaca_client import (  # noqa: E402
    AlpacaClient,
    AlpacaConfigError,
    DEFAULT_FEED as ALPACA_FEED,
    HISTORY_LOOKBACK_MINUTES as ALPACA_HISTORY_MINUTES,
)
from ib_client import (  # noqa: E402
    DELAYED_NOTICE_CODES,
    IBApp,
    create_stock_contract,
)
from model import (  # noqa: E402
    REGIME_BG_COLORS,
    REGIME_COLORS,
    REGIME_NAMES,
    BarAggregator,
    MarkovRegime,
    OHLCBar,
)

# -----------------------------------------------------------------------------
# CONFIGURATION
# -----------------------------------------------------------------------------
BAR_SECONDS = 5
MAX_BARS = 60
HISTORY_DURATION = "300 S"
IB_BAR_SIZE_BY_SECONDS = {
    1: "1 secs",
    5: "5 secs",
    10: "10 secs",
    15: "15 secs",
    30: "30 secs",
    60: "1 min",
}
HISTORY_BAR_SIZE = IB_BAR_SIZE_BY_SECONDS[BAR_SECONDS]
USE_RTH_FOR_HISTORY = True

DATA_MODES = {
    "Delayed (free)": 3,           # reqMarketDataType(3)
    "Real-time": 1,                # reqMarketDataType(1)
}

SOURCES = ("Alpaca", "IBKR TWS")
ALPACA_HISTORY_DURATION_MS = 20_000
ALPACA_POLL_SECONDS = 3.0

DRAW_INTERVAL_MS = 200             # ~5 chart frames per second, only when dirty
CLOCK_INTERVAL_MS = 100            # bar-boundary polling
QUEUE_POLL_MS = 50
MAX_EVENTS_PER_POLL = 1000
CONNECT_TIMEOUT_MS = 10_000
HISTORY_TIMEOUT_MS = 12_000

# Palette
BG = "#0d1117"
PANEL_BG = "#161b22"
BORDER = "#30363d"
FG = "#c9d1d9"
MUTED = "#8b949e"
DIM = "#484f58"
ACCENT_BLUE = "#58a6ff"
GREEN = "#3fb950"
GREEN_BRIGHT = "#7ee787"
AMBER = "#d29922"
RED = "#f85149"
BUTTON_GREEN = "#238636"
BUTTON_GREEN_HOVER = "#2ea043"
BUTTON_RED = "#da3633"
BUTTON_RED_HOVER = "#f85149"
DISABLED_BG = "#21262d"

SANS_FONTS = ["Segoe UI", "SF Pro Text", "Helvetica Neue", "DejaVu Sans", "Arial"]
MONO_FONTS = [
    "JetBrains Mono",
    "Cascadia Code",
    "Consolas",
    "Menlo",
    "DejaVu Sans Mono",
    "Courier New",
]


# -----------------------------------------------------------------------------
# SMALL HELPERS
# -----------------------------------------------------------------------------
def price_decimals(price: float) -> int:
    """Choose display precision based on price magnitude."""
    magnitude = abs(float(price))
    if magnitude >= 1.0:
        return 2
    if magnitude >= 0.01:
        return 4
    if magnitude >= 0.0001:
        return 6
    return 8


def format_price(price: float | None, decimals: int | None = None) -> str:
    if price is None:
        return "---.--"
    d = price_decimals(price) if decimals is None else decimals
    return f"{float(price):.{d}f}"


def format_probability(probability: float) -> str:
    """Format a posterior probability, keeping tiny non-zero values visible."""
    p = float(probability)
    if 0.0 < p < 0.005:
        return "<1%"
    return f"{p:.0%}"


def set_windows_dpi_awareness() -> None:
    """Ask Windows for a crisp (non-blurry) Tk/matplotlib surface."""
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


# -----------------------------------------------------------------------------
# DASHBOARD
# -----------------------------------------------------------------------------
class LiveMarketDashboard:
    """Main application window."""

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Live Market Data Dashboard")
        self.root.geometry("1280x860")
        self.root.minsize(1020, 700)
        self.root.configure(bg=BG)

        # Fonts with sensible cross-platform fallbacks.
        self._available_fonts = self._load_font_families()
        self.font_ui = self._pick_font(SANS_FONTS, 10)
        self.font_ui_small = self._pick_font(SANS_FONTS, 9)
        self.font_ui_bold = self._pick_font(SANS_FONTS, 10, "bold")
        self.font_ui_small_bold = self._pick_font(SANS_FONTS, 9, "bold")
        self.font_title = self._pick_font(MONO_FONTS, 18, "bold")
        self.font_mono = self._pick_font(MONO_FONTS, 10, "bold")
        self.font_mono_small = self._pick_font(MONO_FONTS, 9, "bold")
        self.font_price = self._pick_font(MONO_FONTS, 16, "bold")

        self.style = ttk.Style(self.root)
        try:
            self.style.theme_use("clam")
        except tk.TclError:
            pass
        self._configure_dark_theme()

        # ---- threading / connection state --------------------------------
        self.events: queue.Queue = queue.Queue()
        self.ib_app: IBApp | None = None
        self.alpaca_client: AlpacaClient | None = None
        self._connections: dict[int, IBApp] = {}
        self._conn_seq = 0
        self._conn_id: int | None = None
        self._connections_for: dict[int, str] = {}   # conn_id -> source
        self._connecting = False
        self.connected = False
        self.active_source = "Alpaca"

        # ---- stream / history state --------------------------------------
        self.streaming = False
        self._starting = False
        self._recal_busy = False
        self._active_symbol = ""
        self._session_token = 0

        self._next_hist_req_id = 100
        self._active_hist: dict[int, tuple[str, int]] = {}
        self._hist_timers: dict[int, str] = {}

        self._next_md_req_id = 1
        self._md_req_id: int | None = None

        # Alpaca fallback polling state (used when the WebSocket is connected
        # but silent; off-hours it reports the market as closed instead).
        self._market_open: bool | None = None
        self._market_info: str = ""
        self._alpaca_poll_stop = threading.Event()
        self._alpaca_poll_state: dict = {}
        self._alpaca_poll_thread: threading.Thread | None = None
        self._alpaca_last_status_note: str = ""

        # ---- model and bar data (main thread only) -----------------------
        self.regime_model = MarkovRegime()
        self.aggregator = BarAggregator(BAR_SECONDS, MAX_BARS)
        self._model_calibrated = False

        # ---- UI timers / flags -------------------------------------------
        self._closing = False
        self._dirty_chart = True
        self._after_queue_id: str | None = None
        self._after_draw_id: str | None = None
        self._after_clock_id: str | None = None
        self._connect_timer_id: str | None = None

        self._latest_price: float | None = None
        self._shown_price: float | None = None
        self._badge_text = ""

        self._build_ui()
        self._build_chart()
        self._reset_stats()
        self._set_model_status("Model: idle", MUTED)

        # All recurring UI work is scheduled on the Tk main thread.
        self._after_queue_id = self.root.after(QUEUE_POLL_MS, self._poll_events)
        self._after_draw_id = self.root.after(DRAW_INTERVAL_MS, self._chart_tick)
        self._after_clock_id = self.root.after(CLOCK_INTERVAL_MS, self._clock_tick)

    # ------------------------------------------------------------- fonts/theme
    def _load_font_families(self) -> set[str]:
        try:
            return set(tkfont.families(self.root))
        except tk.TclError:
            return set()

    def _pick_font(self, candidates: list[str], size: int, weight: str = "normal"):
        family = candidates[-1]
        for candidate in candidates:
            if candidate in self._available_fonts:
                family = candidate
                break
        if weight == "normal":
            return (family, size)
        return (family, size, weight)

    def _configure_dark_theme(self) -> None:
        self.root.option_add("*TCombobox*Listbox.background", PANEL_BG)
        self.root.option_add("*TCombobox*Listbox.foreground", FG)
        self.root.option_add("*TCombobox*Listbox.selectBackground", "#1f6feb")
        self.root.option_add("*TCombobox*Listbox.selectForeground", "white")

        s = self.style
        s.configure("TFrame", background=BG)
        s.configure("TLabelframe", background=BG, foreground=FG, bordercolor=BORDER)
        s.configure("TLabelframe.Label", background=BG, foreground=FG,
                    font=self.font_ui_bold)
        s.configure("TLabel", background=BG, foreground=FG, font=self.font_ui)
        s.configure("TButton", background=BUTTON_GREEN, foreground="white",
                    font=self.font_ui_small_bold, padding=(10, 5), borderwidth=0)
        s.map("TButton",
              background=[("active", BUTTON_GREEN_HOVER), ("disabled", DISABLED_BG)],
              foreground=[("disabled", MUTED)])
        s.configure("Accent.TButton", background=BUTTON_RED, foreground="white")
        s.map("Accent.TButton",
              background=[("active", BUTTON_RED_HOVER), ("disabled", DISABLED_BG)],
              foreground=[("disabled", MUTED)])
        s.configure("TEntry", fieldbackground=PANEL_BG, foreground=FG,
                    insertcolor=FG, bordercolor=BORDER, lightcolor=BORDER,
                    darkcolor=BORDER, padding=4)
        s.configure("TCombobox", fieldbackground=PANEL_BG, background=PANEL_BG,
                    foreground=FG, arrowcolor=FG, bordercolor=BORDER,
                    lightcolor=BORDER, darkcolor=BORDER, padding=4)
        s.map("TCombobox",
              fieldbackground=[("readonly", PANEL_BG)],
              foreground=[("readonly", FG)],
              selectbackground=[("readonly", PANEL_BG)],
              selectforeground=[("readonly", FG)],
              background=[("active", BORDER)])
        s.configure("TSeparator", background=BORDER)

    # ------------------------------------------------------------------- UI
    def _build_ui(self) -> None:
        main_frame = ttk.Frame(self.root, padding=15)
        main_frame.grid(row=0, column=0, sticky="nsew")
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(0, weight=1)
        main_frame.rowconfigure(2, weight=1)

        # ----- HEADER -----------------------------------------------------
        header = ttk.Frame(main_frame)
        header.grid(row=0, column=0, sticky="ew", pady=(0, 15))

        tk.Label(
            header,
            text="◈ LIVE REGIME SWITCHING",
            font=self.font_title,
            bg=BG,
            fg=ACCENT_BLUE,
        ).pack(side="left")

        self.status_indicator = tk.Label(
            header,
            text="● DISCONNECTED",
            font=self.font_ui_bold,
            bg=BG,
            fg=RED,
        )
        self.status_indicator.pack(side="right", padx=(10, 0))

        self.data_badge = tk.Label(
            header,
            text="",
            font=self.font_ui_small_bold,
            bg=BG,
            fg=AMBER,
        )
        self.data_badge.pack(side="right", padx=(0, 10))

        # ----- CONTROL PANEL ----------------------------------------------
        control = ttk.LabelFrame(main_frame, text="Control Panel", padding=10)
        control.grid(row=1, column=0, sticky="ew", pady=(0, 15))

        conn_row = ttk.Frame(control)
        conn_row.pack(fill="x", pady=(0, 8))

        ttk.Label(conn_row, text="Source:").pack(side="left", padx=(0, 5))
        self.source_var = tk.StringVar(value="Alpaca")
        source_box = ttk.Combobox(
            conn_row,
            textvariable=self.source_var,
            values=list(SOURCES),
            state="readonly",
            width=10,
            font=self.font_ui_small,
        )
        source_box.pack(side="left", padx=(0, 14))
        source_box.bind("<<ComboboxSelected>>", self._on_source_change)

        ttk.Label(conn_row, text="Host:").pack(side="left", padx=(0, 5))
        self.host_var = tk.StringVar(value="127.0.0.1")
        ttk.Entry(conn_row, textvariable=self.host_var, width=12,
                  font=self.font_mono_small).pack(side="left", padx=(0, 12))

        ttk.Label(conn_row, text="Port:").pack(side="left", padx=(0, 5))
        self.port_var = tk.StringVar(value="7497")
        ttk.Entry(conn_row, textvariable=self.port_var, width=7,
                  font=self.font_mono_small).pack(side="left", padx=(0, 12))

        ttk.Label(conn_row, text="Client ID:").pack(side="left", padx=(0, 5))
        self.client_id_var = tk.StringVar(value="1")
        ttk.Entry(conn_row, textvariable=self.client_id_var, width=5,
                  font=self.font_mono_small).pack(side="left", padx=(0, 12))

        self.connect_btn = ttk.Button(conn_row, text="Connect", command=self.connect_source)
        self.connect_btn.pack(side="left", padx=(0, 5))
        self.disconnect_btn = ttk.Button(
            conn_row,
            text="Disconnect",
            command=self.disconnect_source,
            state="disabled",
            style="Accent.TButton",
        )
        self.disconnect_btn.pack(side="left")

        ttk.Separator(control, orient="horizontal").pack(fill="x", pady=8)

        data_row = ttk.Frame(control)
        data_row.pack(fill="x")

        ttk.Label(data_row, text="Symbol:").pack(side="left", padx=(0, 5))
        self.symbol_var = tk.StringVar(value="AAPL")
        ttk.Entry(data_row, textvariable=self.symbol_var, width=9,
                  font=self.font_mono_small).pack(side="left", padx=(0, 12))

        ttk.Label(data_row, text="Data:").pack(side="left", padx=(0, 5))
        self.data_mode_var = tk.StringVar(value="Delayed (free)")
        data_mode_box = ttk.Combobox(
            data_row,
            textvariable=self.data_mode_var,
            values=list(DATA_MODES.keys()),
            state="readonly",
            width=15,
            font=self.font_ui_small,
        )
        data_mode_box.pack(side="left", padx=(0, 12))

        self.stream_btn = ttk.Button(
            data_row, text="▶ Start Stream", command=self.toggle_stream, state="disabled"
        )
        self.stream_btn.pack(side="left", padx=(0, 5))

        self.recal_btn = ttk.Button(
            data_row,
            text="⟳ Recalibrate",
            command=self.recalibrate_model,
            state="disabled",
        )
        self.recal_btn.pack(side="left")

        price_frame = ttk.Frame(data_row)
        price_frame.pack(side="right")
        ttk.Label(price_frame, text="Last Price:", font=self.font_ui).pack(
            side="left", padx=(0, 5)
        )
        self.price_label = tk.Label(
            price_frame,
            text="---.--",
            font=self.font_price,
            bg=BG,
            fg=GREEN_BRIGHT,
        )
        self.price_label.pack(side="left")

        # ----- CHART FRAME ------------------------------------------------
        chart_frame = ttk.LabelFrame(
            main_frame,
            text=f"Live OHLC with Markov Regime ({BAR_SECONDS}s Bars)",
            padding=10,
        )
        chart_frame.grid(row=2, column=0, sticky="nsew")
        chart_frame.columnconfigure(0, weight=1)
        chart_frame.rowconfigure(0, weight=1)
        self.chart_container = ttk.Frame(chart_frame)
        self.chart_container.grid(row=0, column=0, sticky="nsew")
        self.chart_container.columnconfigure(0, weight=1)
        self.chart_container.rowconfigure(0, weight=1)

        # ----- STATISTICS BAR ---------------------------------------------
        stats = ttk.Frame(main_frame)
        stats.grid(row=3, column=0, sticky="ew", pady=(10, 0))

        self.stats_labels: dict[str, tk.Label] = {}
        self._make_stat(stats, "Bars", "0")
        self._make_stat(stats, "High", "--")
        self._make_stat(stats, "Low", "--")
        self._make_stat(stats, "Regime", "--")

        conf_frame = ttk.Frame(stats)
        conf_frame.pack(side="left", padx=15)
        ttk.Label(conf_frame, text="Regime Prob:", font=self.font_ui_small).pack(
            side="left"
        )
        self.prob_labels: list[tk.Label] = []
        for index, name in enumerate(REGIME_NAMES):
            label = tk.Label(
                conf_frame,
                text=f"{name} 33%",
                font=self.font_mono_small,
                bg=BG,
                fg=REGIME_COLORS[index],
            )
            label.pack(side="left", padx=(6, 0))
            self.prob_labels.append(label)

        self._make_stat(stats, "Ticks/Bar", "0")

        # ----- FOOTER -----------------------------------------------------
        footer = ttk.Frame(main_frame)
        footer.grid(row=4, column=0, sticky="ew", pady=(8, 0))
        self.info_label = tk.Label(
            footer,
            text="Ready.",
            anchor="w",
            justify="left",
            bg=BG,
            fg=MUTED,
            font=self.font_ui_small,
        )
        self.info_label.pack(side="left", fill="x", expand=True)

        self.model_status_label = tk.Label(
            footer,
            text="Model: idle",
            anchor="e",
            bg=BG,
            fg=MUTED,
            font=self.font_ui_small_bold,
        )
        self.model_status_label.pack(side="right", padx=(10, 0))

    def _make_stat(self, parent, name: str, initial: str) -> None:
        frame = ttk.Frame(parent)
        frame.pack(side="left", padx=15)
        ttk.Label(frame, text=f"{name}:", font=self.font_ui_small).pack(side="left")
        value = tk.Label(
            frame,
            text=initial,
            font=self.font_mono,
            bg=BG,
            fg=MUTED,
        )
        value.pack(side="left", padx=(5, 0))
        self.stats_labels[name] = value

    def _set_info(self, text: str) -> None:
        if hasattr(self, "info_label"):
            self.info_label.config(text=text)

    def _set_model_status(self, text: str, color: str) -> None:
        if hasattr(self, "model_status_label"):
            self.model_status_label.config(text=text, fg=color)

    def _set_data_badge(self, text: str, color: str = AMBER) -> None:
        if self._badge_text == text:
            if text:
                self.data_badge.config(fg=color)
            return
        self._badge_text = text
        self.data_badge.config(text=text, fg=color)

    def _update_data_badge(self) -> None:
        if self.active_source == "Alpaca":
            self._set_data_badge(f"● ALPACA · {ALPACA_FEED.upper()}", GREEN_BRIGHT)
            return
        mode = DATA_MODES.get(self.data_mode_var.get(), 3)
        if mode in (3, 4):
            self._set_data_badge("● DELAYED", AMBER)
        else:
            self._set_data_badge("● REAL-TIME", GREEN_BRIGHT)

    def _on_source_change(self, _event=None) -> None:
        if self.connected or self._connecting or self.streaming or self._starting:
            # Keep the active source while a connection/stream exists.
            self.source_var.set(self.active_source)
            return
        self._set_data_badge("")
        source = self.source_var.get()
        if source == "Alpaca":
            self._set_info(
                "Alpaca mode selected. Keys are read from "
                "market_regime_dashboard\\.env. Click Connect."
            )
        else:
            self._set_info(
                "IBKR TWS mode selected. Start TWS/Gateway, enable the API "
                "socket, then click Connect."
            )

    # ---------------------------------------------------------------- chart
    def _build_chart(self) -> None:
        plt.style.use("dark_background")
        self.fig, self.ax = plt.subplots(figsize=(12, 6), facecolor=BG)
        # Set margins once; calling tight_layout on every 200ms refresh is
        # wasteful and can make the chart twitch while resizing.
        self.fig.subplots_adjust(left=0.07, right=0.925, top=0.91, bottom=0.14)

        self.canvas = FigureCanvasTkAgg(self.fig, self.chart_container)
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")
        self._dirty_chart = True
        self._redraw_chart()
        self._dirty_chart = False

    def _style_axes(self) -> None:
        ax = self.ax
        ax.set_facecolor(PANEL_BG)
        ax.tick_params(colors=MUTED, labelsize=9)
        for spine in ax.spines.values():
            spine.set_color(BORDER)
        ax.grid(True, alpha=0.2, color=BORDER, linestyle="--")
        ax.set_xlabel("Time", color=MUTED, fontsize=9)
        ax.set_ylabel("Price", color=MUTED, fontsize=9)

    def _draw_placeholder(self) -> None:
        self.ax.set_title(
            "Waiting for data...", color=FG, fontsize=12, fontweight="bold"
        )
        self.ax.set_xticks([])
        self.ax.set_yticks([])

    def _redraw_chart(self) -> None:
        self.ax.clear()
        self._style_axes()

        bars, current = self.aggregator.snapshot()
        if current is not None:
            # Preview the forming bar with the current filtered regime; do NOT
            # call the filter here or the Markov state would advance twice.
            current.regime = self.regime_model.current_state

        all_bars = list(bars)
        if current is not None:
            all_bars.append(current)

        if not all_bars:
            self._draw_placeholder()
            self.canvas.draw_idle()
            return

        all_prices = [b.low for b in all_bars] + [b.high for b in all_bars]
        price_min, price_max = min(all_prices), max(all_prices)
        price_range = price_max - price_min
        if price_range > 0:
            padding = price_range * 0.12
        else:
            padding = max(abs(price_max) * 0.002, 1e-6)
        y_min, y_max = price_min - padding, price_max + padding

        max_abs = max(abs(y_min), abs(y_max))
        decimals = price_decimals(max_abs) if max_abs > 0 else 2
        if price_range > 0:
            body_epsilon = max(price_range * 0.002, 1e-9)
        else:
            body_epsilon = max(abs(price_max) * 1e-5, 1e-9)

        width = 0.62
        n = len(all_bars)
        for i, bar in enumerate(all_bars):
            regime = int(bar.regime)
            if regime < 0 or regime >= len(REGIME_BG_COLORS):
                regime = 0

            self.ax.add_patch(
                Rectangle(
                    (i - 0.5, y_min),
                    1.0,
                    y_max - y_min,
                    facecolor=REGIME_BG_COLORS[regime],
                    alpha=0.45,
                    linewidth=0,
                    zorder=0,
                )
            )

            if bar.close >= bar.open:
                color, edge_color = GREEN, GREEN_BRIGHT
            else:
                color, edge_color = RED, "#ff7b72"

            body_bottom = min(bar.open, bar.close)
            body_height = max(abs(bar.close - bar.open), body_epsilon)
            self.ax.add_patch(
                Rectangle(
                    (i - width / 2.0, body_bottom),
                    width,
                    body_height,
                    facecolor=color,
                    edgecolor=edge_color,
                    linewidth=1.2,
                    alpha=0.95,
                    zorder=2,
                )
            )
            self.ax.vlines(i, bar.low, bar.high, color=edge_color, linewidth=1.2,
                           zorder=1)

            if i == n - 1 and current is not None:
                self.ax.axvline(
                    x=i,
                    color=ACCENT_BLUE,
                    alpha=0.35,
                    linestyle=":",
                    linewidth=1.5,
                    zorder=1,
                )

        # Last price line + right-margin price tag.
        last_price = all_bars[-1].close
        self.ax.axhline(
            last_price, color=ACCENT_BLUE, alpha=0.35, linestyle="--",
            linewidth=1.0, zorder=1
        )
        self.ax.text(
            1.0,
            last_price,
            f" {format_price(last_price, decimals)} ",
            transform=self.ax.get_yaxis_transform(),
            va="center",
            ha="left",
            fontsize=8,
            fontweight="bold",
            color=BG,
            bbox=dict(boxstyle="round,pad=0.25", facecolor=ACCENT_BLUE,
                      edgecolor="none"),
            clip_on=False,
            zorder=5,
        )

        # Keep at most 8 time labels, evenly spaced, including first and last.
        tick_count = min(8, n)
        if tick_count <= 1:
            tick_indices = [0]
        else:
            tick_indices = sorted(
                {
                    int(round(i * (n - 1) / (tick_count - 1)))
                    for i in range(tick_count)
                }
            )
        self.ax.set_xticks(tick_indices)
        self.ax.set_xticklabels(
            [all_bars[i].timestamp.strftime("%H:%M:%S") for i in tick_indices],
            fontsize=8,
        )
        self.ax.set_xlim(-0.5, max(self.aggregator.max_bars - 0.5, n - 0.5))
        self.ax.set_ylim(y_min, y_max)
        self.ax.yaxis.set_major_formatter(
            FuncFormatter(lambda value, _pos: f"{value:.{decimals}f}")
        )

        handles = [
            Patch(
                facecolor=REGIME_BG_COLORS[i],
                edgecolor=REGIME_COLORS[i],
                label=REGIME_NAMES[i],
                alpha=0.85,
            )
            for i in range(3)
        ]
        legend = self.ax.legend(
            handles=handles,
            loc="upper left",
            ncol=3,
            frameon=True,
            facecolor=PANEL_BG,
            edgecolor=BORDER,
            fontsize=8,
            borderpad=0.4,
            handlelength=1.2,
            columnspacing=1.0,
            framealpha=0.9,
        )
        for text in legend.get_texts():
            text.set_color(MUTED)

        symbol = self._active_symbol or "-"
        state = self.regime_model.current_state
        confidence = float(self.regime_model.state_probs[state])
        self.ax.set_title(
            f"{symbol}  ·  Regime: {REGIME_NAMES[state]} "
            f"({format_probability(confidence)})  ·  {n} bars  ·  {BAR_SECONDS}s",
            color=FG,
            fontsize=11,
            fontweight="bold",
            pad=10,
        )
        self.canvas.draw_idle()

    def _chart_tick(self) -> None:
        if self._closing:
            return
        try:
            if self._dirty_chart:
                self._redraw_chart()
                self._update_stats()
                self._dirty_chart = False
        except Exception as exc:
            self._set_info(f"Chart update error: {exc}")
        finally:
            if not self._closing:
                self._after_draw_id = self.root.after(DRAW_INTERVAL_MS, self._chart_tick)

    # ---------------------------------------------------------------- stats
    def _reset_stats(self) -> None:
        for name, text in (
            ("Bars", "0"),
            ("High", "--"),
            ("Low", "--"),
            ("Regime", "--"),
            ("Ticks/Bar", "0"),
        ):
            if name in self.stats_labels:
                self.stats_labels[name].config(text=text, fg=MUTED)
        if hasattr(self, "prob_labels"):
            for index, label in enumerate(self.prob_labels):
                label.config(
                    text=f"{REGIME_NAMES[index]} 33%",
                    fg=REGIME_COLORS[index],
                )

    def _update_stats(self) -> None:
        bars, current = self.aggregator.snapshot()
        all_bars = list(bars)
        if current is not None:
            all_bars.append(current)

        if all_bars:
            self.stats_labels["Bars"].config(text=str(len(all_bars)), fg=MUTED)
            high = max(bar.high for bar in all_bars)
            low = min(bar.low for bar in all_bars)
            self.stats_labels["High"].config(text=format_price(high), fg=FG)
            self.stats_labels["Low"].config(text=format_price(low), fg=FG)

            state = self.regime_model.current_state
            self.stats_labels["Regime"].config(
                text=REGIME_NAMES[state], fg=REGIME_COLORS[state]
            )
            self.stats_labels["Ticks/Bar"].config(
                text=str(current.tick_count) if current is not None else "—",
                fg=MUTED,
            )

        for index, label in enumerate(self.prob_labels):
            probability = float(self.regime_model.state_probs[index])
            label.config(
                text=f"{REGIME_NAMES[index]} {format_probability(probability)}",
                fg=REGIME_COLORS[index] if probability >= 0.05 else DIM,
            )

    def _reset_price_display(self) -> None:
        self._latest_price = None
        self._shown_price = None
        self.price_label.config(text="---.--", fg=GREEN_BRIGHT)

    def _flush_price_display(self) -> None:
        if self._latest_price is not None and self._latest_price != self._shown_price:
            price = self._latest_price
            self.price_label.config(text=format_price(price))
            self._shown_price = price

    # --------------------------------------------------------- event plumbing
    def _cancel_after(self, after_id: str | None) -> None:
        if not after_id:
            return
        try:
            self.root.after_cancel(after_id)
        except tk.TclError:
            pass

    def _cancel_connect_timer(self) -> None:
        if self._connect_timer_id:
            self._cancel_after(self._connect_timer_id)
            self._connect_timer_id = None

    def _poll_events(self) -> None:
        if self._closing:
            return
        try:
            for _ in range(MAX_EVENTS_PER_POLL):
                try:
                    event = self.events.get_nowait()
                except queue.Empty:
                    break
                try:
                    self._handle_event(event)
                except Exception as exc:
                    self._set_info(f"Event handling error: {exc}")
            self._flush_price_display()
        finally:
            if not self._closing:
                self._after_queue_id = self.root.after(QUEUE_POLL_MS, self._poll_events)

    def _handle_event(self, event: tuple) -> None:
        kind = event[0]
        if kind == "connected":
            self._on_ib_connected(event[1])
        elif kind == "connect_failed":
            self._on_connect_failed(event[1], event[2])
        elif kind == "disconnected":
            self._on_ib_disconnected(event[1], event[2])
        elif kind == "reader_error":
            self._on_reader_error(event[1], event[2])
        elif kind == "reader_stopped":
            self._on_reader_stopped(event[1])
        elif kind == "tick":
            self._on_tick_event(event[1], event[2], event[3], event[4])
        elif kind == "hist_done":
            self._on_history_event(event[1], event[2], None)
        elif kind == "hist_error":
            self._on_history_event(event[1], event[2], event[3])
        elif kind == "ib_error":
            self._on_ib_error(event[1], event[2], event[3])
        elif kind == "ib_notice":
            self._on_ib_notice(event[1], event[2], event[3], event[4])
        elif kind == "alpaca_connected":
            self._on_alpaca_connected(event[1], event[2])
        elif kind == "alpaca_connect_failed":
            self._on_alpaca_connect_failed(event[1], event[2])
        elif kind == "alpaca_disconnected":
            self._on_alpaca_disconnected(event[1], event[2])
        elif kind == "alpaca_hist_done":
            self._on_alpaca_history_done(event[1], event[2], event[3])
        elif kind == "alpaca_hist_error":
            self._on_alpaca_history_error(event[1], event[2], event[3])
        elif kind == "alpaca_tick":
            self._on_alpaca_tick(event[1], event[2], event[3], event[4])
        elif kind == "alpaca_market_clock":
            self._on_alpaca_market_clock(event[1], event[2], event[3], event[4])
        elif kind == "alpaca_status":
            self._on_alpaca_status(event[1], event[2])
        elif kind == "alpaca_stream_ready":
            self._on_alpaca_stream_ready(event[1], event[2])
        elif kind == "alpaca_stream_failed":
            self._on_alpaca_stream_failed(event[1], event[2], event[3])
        elif kind == "alpaca_ws_ready":
            self._on_alpaca_ws_ready(event[1], event[2])
        elif kind == "alpaca_reader_stopped":
            self._on_alpaca_reader_stopped(event[1])

    # ---------------------------------------------------------- source choice
    def connect_source(self) -> None:
        if self.connected or self._connecting:
            return
        source = self.source_var.get()
        self.active_source = source
        self._set_data_badge("")
        if source == "Alpaca":
            self.connect_alpaca()
        else:
            self.connect_ib()

    def disconnect_source(self) -> None:
        if self._connections_for.get(self._conn_id or -1) == "Alpaca":
            self.disconnect_alpaca()
        elif (self._conn_id is None and self.alpaca_client is not None
              and self.active_source == "Alpaca"):
            self.disconnect_alpaca()
        else:
            self.disconnect_ib()

    def _set_connected_ui(self, source: str) -> None:
        self.connect_btn.config(state="disabled")
        self.disconnect_btn.config(state="normal")
        self.stream_btn.config(state="normal")
        self.recal_btn.config(state="disabled")
        self.status_indicator.config(text="● CONNECTED", fg=GREEN_BRIGHT)
        self._set_data_badge("")
        self._set_model_status("Model: idle", MUTED)
        if source == "Alpaca":
            self._set_info(
                f"Connected to Alpaca ({ALPACA_FEED.upper()} feed, paper keys). "
                "Enter a symbol and start streaming. Historical calibration "
                f"uses the last {ALPACA_HISTORY_MINUTES // (60 * 24)} days of "
                "1-minute IEX bars."
            )
        else:
            self._set_info("Connected to TWS. Enter a symbol and start streaming.")

    # ------------------------------------------------------------ connection
    def _discard_connection(self, conn_id: int) -> None:
        app = self._connections.pop(conn_id, None)
        if app is not None:
            try:
                app.disconnect()
            except Exception:
                pass

    def _run_ib(self, app: IBApp, host: str, port: int, client_id: int,
                conn_id: int) -> None:
        try:
            app.connect(host, port, client_id)
        except Exception as exc:
            self.events.put(("connect_failed", conn_id, str(exc)))
            self.events.put(("reader_stopped", conn_id))
            return

        if app.isConnected():
            try:
                app.run()
            except Exception as exc:
                self.events.put(("reader_error", conn_id, str(exc)))
        else:
            self.events.put(
                ("connect_failed", conn_id, "Could not open a socket to TWS/Gateway.")
            )
        self.events.put(("reader_stopped", conn_id))

    def connect_ib(self) -> None:
        if self.connected or self._connecting:
            return

        host = self.host_var.get().strip() or "127.0.0.1"
        try:
            port = int(self.port_var.get().strip())
            client_id = int(self.client_id_var.get().strip())
        except ValueError:
            messagebox.showerror("Invalid connection settings",
                                 "Port and Client ID must be integers.")
            return
        if not (1 <= port <= 65535):
            messagebox.showerror("Invalid port", "Port must be between 1 and 65535.")
            return
        if client_id < 0:
            messagebox.showerror("Invalid client ID",
                                 "Client ID must be zero or a positive integer.")
            return

        self._conn_seq += 1
        conn_id = self._conn_seq
        app = IBApp(self.events, conn_id)
        self._connections[conn_id] = app
        self._connections_for[conn_id] = "IBKR TWS"
        self._conn_id = conn_id
        self.ib_app = app
        self._connecting = True
        self.connected = False

        self.connect_btn.config(state="disabled")
        self.disconnect_btn.config(state="normal")
        self.stream_btn.config(state="disabled")
        self.recal_btn.config(state="disabled")
        self.status_indicator.config(text="● CONNECTING", fg=AMBER)
        self._set_data_badge("")
        self._set_info(f"Connecting to {host}:{port} (client id {client_id})...")

        thread = threading.Thread(
            target=self._run_ib,
            args=(app, host, port, client_id, conn_id),
            daemon=True,
            name=f"ib-reader-{conn_id}",
        )
        thread.start()

        self._connect_timer_id = self.root.after(
            CONNECT_TIMEOUT_MS, lambda cid=conn_id: self._on_connect_timeout(cid)
        )

    def _on_connect_timeout(self, conn_id: int) -> None:
        self._connect_timer_id = None
        if conn_id != self._conn_id or not self._connecting:
            return

        app = self._connections.get(conn_id)
        self._connecting = False
        self.connected = False
        self._conn_id = None
        self.ib_app = None
        if app is not None:
            try:
                app.disconnect()
            except Exception:
                pass
        self._set_disconnected_ui()
        message = (
            f"Timed out connecting to TWS at {self.host_var.get().strip()}:"
            f"{self.port_var.get().strip()}. Is TWS/Gateway running and the API "
            "port enabled?"
        )
        self._set_info(message)
        messagebox.showerror("Connection failed", message)

    def _on_connect_failed(self, conn_id: int, message: str) -> None:
        if conn_id != self._conn_id:
            self._discard_connection(conn_id)
            return

        self._cancel_connect_timer()
        self._stop_stream_internal()
        self._connecting = False
        self.connected = False
        self._conn_id = None
        self.ib_app = None
        self._discard_connection(conn_id)
        self._set_disconnected_ui()
        self._set_info(f"Connection failed: {message}")
        if not self._closing:
            messagebox.showerror("Connection failed", message)

    def _on_ib_connected(self, conn_id: int) -> None:
        if self._connections_for.get(conn_id) != "IBKR TWS":
            return
        app = self._connections.get(conn_id)
        if conn_id != self._conn_id or not self._connecting or app is None:
            # Stale connection (timed out or user disconnected): close it.
            self._discard_connection(conn_id)
            return

        self._cancel_connect_timer()
        self._connecting = False
        self.connected = True
        self.active_source = "IBKR TWS"
        self.source_var.set("IBKR TWS")
        self.ib_app = app

        self._set_connected_ui("IBKR TWS")

    def _handle_connection_loss(self, reason: str) -> None:
        conn_id = self._conn_id
        self._stop_stream_internal()
        self._cancel_connect_timer()
        self.connected = False
        self._connecting = False
        self._conn_id = None
        self.ib_app = None
        if conn_id is not None:
            self._discard_connection(conn_id)
        self._set_disconnected_ui()
        self._set_info(f"Disconnected: {reason}")
        if not self._closing:
            messagebox.showwarning("Connection lost", reason)

    def _on_ib_disconnected(self, conn_id: int, reason: str) -> None:
        if self._connections_for.get(conn_id) != "IBKR TWS":
            return
        if conn_id != self._conn_id:
            self._discard_connection(conn_id)
            return
        self._handle_connection_loss(reason)

    def _on_reader_error(self, conn_id: int, message: str) -> None:
        if conn_id != self._conn_id:
            return
        self._handle_connection_loss(f"IB reader error: {message}")

    def _on_reader_stopped(self, conn_id: int) -> None:
        if self._connections_for.get(conn_id) != "IBKR TWS":
            return
        if conn_id == self._conn_id:
            if self.connected or self._connecting or self.streaming or self._starting:
                self._handle_connection_loss("IB API reader loop ended.")
            else:
                self._discard_connection(conn_id)
        else:
            self._discard_connection(conn_id)

    def _set_disconnected_ui(self) -> None:
        self.connect_btn.config(state="normal")
        self.disconnect_btn.config(state="disabled")
        self.stream_btn.config(
            text="▶ Start Stream", style="TButton", state="disabled"
        )
        self.recal_btn.config(state="disabled")
        self.status_indicator.config(text="● DISCONNECTED", fg=RED)
        self._set_data_badge("")
        self._set_model_status("Model: idle", MUTED)

    def disconnect_ib(self) -> None:
        if (self._conn_id is None and self.ib_app is None
                and not self._connecting and not self.connected):
            return

        app = self.ib_app
        was_active = self.streaming or self._starting

        self._stop_stream_internal()
        self._cancel_connect_timer()

        # Invalidate the connection before closing so late callbacks are stale.
        conn_id = self._conn_id
        self._conn_id = None
        self.ib_app = None
        self.connected = False
        self._connecting = False
        if app is not None:
            try:
                app.disconnect()
            except Exception:
                pass
        if conn_id is not None:
            self._connections_for.pop(conn_id, None)
        # Keep the old app in _connections until its reader thread stops, so
        # any late "connected" callback can still be disconnected as stale.

        self._set_disconnected_ui()
        self._set_info("Disconnected." if not was_active else "Stream stopped and disconnected.")

    # ---------------------------------------------------------------- streaming
    def _stop_stream_internal(self) -> None:
        """Cancel live/history work and return to the connected-idle state."""
        self._session_token += 1
        self.streaming = False
        self._starting = False
        self._recal_busy = False

        # Cancel pending historical requests and their timeout timers.
        for req_id in list(self._active_hist.keys()):
            timer_id = self._hist_timers.pop(req_id, None)
            self._cancel_after(timer_id)
            if self.ib_app is not None:
                try:
                    self.ib_app.cancel_historical_data(req_id)
                except Exception:
                    pass
                self.ib_app.discard_historical_request(req_id)
        for timer_id in list(self._hist_timers.values()):
            self._cancel_after(timer_id)
        self._hist_timers.clear()
        self._active_hist.clear()

        if self.ib_app is not None and self._md_req_id is not None:
            try:
                self.ib_app.cancelMktData(self._md_req_id)
            except Exception:
                pass
        self._md_req_id = None

        self._stop_alpaca_poll()
        if self.alpaca_client is not None:
            try:
                self.alpaca_client.stop_trade_stream()
            except Exception:
                pass

        self.stream_btn.config(
            text="▶ Start Stream",
            style="TButton",
            state="normal" if self.connected else "disabled",
        )
        self.recal_btn.config(state="disabled")
        self._set_data_badge("")
        if self.connected:
            self.status_indicator.config(text="● CONNECTED", fg=GREEN_BRIGHT)

    def toggle_stream(self) -> None:
        if self.streaming or self._starting:
            self.stop_stream()
        else:
            self.start_stream()

    def stop_stream(self) -> None:
        was_starting = self._starting
        was_streaming = self.streaming
        self._stop_stream_internal()
        if was_starting:
            self._set_info("Start cancelled.")
            self._set_model_status("Model: idle", MUTED)
        elif was_streaming:
            self._set_info("Stream stopped.")
            self._set_model_status("Model: idle", MUTED)

    def start_stream(self) -> None:
        if not self.connected:
            return
        if self.streaming or self._starting:
            return

        symbol = self.symbol_var.get().strip().upper()
        if not symbol:
            messagebox.showerror("Invalid symbol", "Please enter a symbol.")
            return

        self._session_token += 1
        token = self._session_token
        self._starting = True
        self._active_symbol = symbol
        self._recal_busy = False

        # Fresh model / chart data for the new symbol.
        self.regime_model = MarkovRegime()
        self._model_calibrated = False
        self.aggregator.clear()
        self._md_req_id = None
        self._reset_stats()
        self._reset_price_display()
        self._set_model_status("Model: calibrating...", AMBER)
        self._dirty_chart = True

        self.stream_btn.config(text="■ Cancel", style="Accent.TButton", state="normal")
        self.recal_btn.config(state="disabled")
        self.status_indicator.config(text=f"● CALIBRATING {symbol}", fg=AMBER)
        self._update_data_badge()

        if self.active_source == "Alpaca":
            self._set_info(
                f"Fetching {ALPACA_HISTORY_MINUTES // (60 * 24)} days of 1-minute "
                f"bars for {symbol}..."
            )
            self._start_alpaca_stream(symbol, token)
            return
        if self.ib_app is None:
            self._fail_start("Not connected to TWS.")
            return
        self._set_info(
            f"Requesting {HISTORY_DURATION} of {HISTORY_BAR_SIZE} bars for {symbol}..."
        )

        req_id = self._next_hist_req_id
        self._next_hist_req_id += 1
        self._active_hist[req_id] = ("start", token)
        try:
            self.ib_app.request_historical_data(
                req_id,
                create_stock_contract(symbol),
                HISTORY_DURATION,
                HISTORY_BAR_SIZE,
                USE_RTH_FOR_HISTORY,
            )
        except Exception as exc:
            self._active_hist.pop(req_id, None)
            self._handle_history_result("start", token, [], str(exc))
            return

        self._hist_timers[req_id] = self.root.after(
            HISTORY_TIMEOUT_MS, lambda rid=req_id: self._on_hist_timeout(rid)
        )

    def recalibrate_model(self) -> None:
        if not (self.connected and self.streaming and not self._starting):
            return
        if self._recal_busy or self.ib_app is None:
            return
        symbol = self._active_symbol
        if not symbol:
            return

        self._recal_busy = True
        self.recal_btn.config(state="disabled")
        self._set_info(f"Recalibrating regime model for {symbol}...")

        if self.active_source == "Alpaca":
            self._start_alpaca_history("recal", self._session_token, symbol)
            return
        if self.ib_app is None:
            self._recal_busy = False
            self.recal_btn.config(state="normal")
            return

        req_id = self._next_hist_req_id
        self._next_hist_req_id += 1
        self._active_hist[req_id] = ("recal", self._session_token)
        try:
            self.ib_app.request_historical_data(
                req_id,
                create_stock_contract(symbol),
                HISTORY_DURATION,
                HISTORY_BAR_SIZE,
                USE_RTH_FOR_HISTORY,
            )
        except Exception as exc:
            self._active_hist.pop(req_id, None)
            self._recal_busy = False
            self.recal_btn.config(state="normal")
            self._set_info(f"Recalibration failed: {exc}")
            return

        self._hist_timers[req_id] = self.root.after(
            HISTORY_TIMEOUT_MS, lambda rid=req_id: self._on_hist_timeout(rid)
        )

    def _on_hist_timeout(self, req_id: int) -> None:
        self._hist_timers.pop(req_id, None)
        active = self._active_hist.pop(req_id, None)
        if active is None:
            return

        if self.ib_app is not None:
            try:
                self.ib_app.cancel_historical_data(req_id)
            except Exception:
                pass
            self.ib_app.discard_historical_request(req_id)

        purpose, token = active
        self._handle_history_result(
            purpose, token, [], "Timed out waiting for historical data from TWS."
        )

    def _on_history_event(self, conn_id: int, req_id: int,
                          error_message: str | None) -> None:
        if self._connections_for.get(conn_id) != "IBKR TWS":
            return
        if conn_id != self._conn_id or self.ib_app is None:
            app = self._connections.get(conn_id)
            if app is not None:
                app.discard_historical_request(req_id)
            return

        active = self._active_hist.pop(req_id, None)
        timer_id = self._hist_timers.pop(req_id, None)
        self._cancel_after(timer_id)

        bars, stored_error = self.ib_app.take_historical(req_id)
        if active is None:
            return

        purpose, token = active
        error = error_message or stored_error
        if error is None and not bars:
            error = "No historical bars were returned for that symbol/window."
        if error is not None:
            bars = []
        self._handle_history_result(purpose, token, bars, error)

    @staticmethod
    def _convert_historical_bars(records: list[dict]) -> list[OHLCBar]:
        bars: list[OHLCBar] = []
        for record in records:
            try:
                timestamp = record["timestamp"]
                open_price = float(record["open"])
                high = float(record["high"])
                low = float(record["low"])
                close = float(record["close"])
            except (KeyError, TypeError, ValueError):
                continue
            if not isinstance(timestamp, datetime):
                continue
            if not all(math.isfinite(v) for v in (open_price, high, low, close)):
                continue
            if close <= 0 or high < low:
                continue
            bar = OHLCBar(timestamp, open_price)
            bar.high = high
            bar.low = low
            bar.close = close
            bar.tick_count = 0
            bars.append(bar)
        bars.sort(key=lambda bar: bar.timestamp)
        return bars

    def _fail_start(self, message: str) -> None:
        self._starting = False
        self.stream_btn.config(
            text="▶ Start Stream",
            style="TButton",
            state="normal" if self.connected else "disabled",
        )
        self.recal_btn.config(state="disabled")
        if self.connected:
            self.status_indicator.config(text="● CONNECTED", fg=GREEN_BRIGHT)
        else:
            self.status_indicator.config(text="● DISCONNECTED", fg=RED)
        self._set_data_badge("")
        self._set_model_status("Model: idle", MUTED)
        self._set_info(f"Start failed: {message}")
        if not self._closing:
            messagebox.showerror(
                "Could not start stream",
                f"{self._active_symbol or 'Request'}: {message}",
            )

    def _handle_history_result(self, purpose: str, token: int,
                               raw_bars: list[dict],
                               error: str | None) -> None:
        if purpose == "start":
            if token != self._session_token or not self._starting:
                return
            if error:
                self._fail_start(error)
                return

            hist_bars = self._convert_historical_bars(raw_bars)
            if not hist_bars:
                self._fail_start("The data source returned no usable bars.")
                return

            model = MarkovRegime()
            report = model.calibrate(hist_bars)
            calibrated = report.success

            # Filter the historical bars to obtain the regime label of each
            # seeded candle and the prior belief for the first live bar.
            model.reset_state()
            for bar in hist_bars:
                model.update_bar(bar)
            self.regime_model = model
            self._model_calibrated = calibrated

            start_index = max(0, len(hist_bars) - self.aggregator.max_bars)
            self.aggregator.seed(hist_bars[start_index:])

            self._md_req_id = self._next_md_req_id
            self._next_md_req_id += 1
            self._dirty_chart = True
            self._update_stats()

            if self.active_source == "Alpaca":
                if not self._begin_alpaca_live(self._active_symbol):
                    return
                self._update_data_badge()
                if report.success:
                    self._set_model_status("Model: calibrated", GREEN)
                    self._set_info(
                        f"Calibrated {self._active_symbol}: {report.message}. "
                        "Opening Alpaca trade stream..."
                    )
                else:
                    self._set_model_status("Model: defaults (uncalibrated)", AMBER)
                    self._set_info(
                        f"Started {self._active_symbol} with default regimes: "
                        f"{report.message}. Opening Alpaca trade stream..."
                    )
                return

            # IBKR: subscribe to live trades.  A fresh reqId per session makes
            # late ticks from a previous/cancelled stream easy to ignore.
            try:
                if self.ib_app is None:
                    raise RuntimeError("Not connected to TWS.")
                data_type = DATA_MODES.get(self.data_mode_var.get(), 3)
                self.ib_app.reqMarketDataType(data_type)
                self.ib_app.reqMktData(
                    self._md_req_id,
                    create_stock_contract(self._active_symbol),
                    "",
                    False,
                    False,
                    [],
                )
            except Exception as exc:
                self._md_req_id = None
                self._fail_start(str(exc))
                return

            self._starting = False
            self.streaming = True
            self.stream_btn.config(
                text="■ Stop Stream", style="Accent.TButton", state="normal"
            )
            self.recal_btn.config(state="normal")
            self.status_indicator.config(
                text=f"● STREAMING {self._active_symbol}", fg=ACCENT_BLUE
            )
            self._update_data_badge()
            self._dirty_chart = True
            self._update_stats()

            if report.success:
                self._set_model_status("Model: calibrated", GREEN)
                self._set_info(
                    f"Calibrated {self._active_symbol}: {report.message}. "
                    "Streaming live data."
                )
            else:
                self._set_model_status("Model: defaults (uncalibrated)", AMBER)
                self._set_info(
                    f"Started {self._active_symbol} with default regimes: "
                    f"{report.message}."
                )
            return

        # ---- recalibration while streaming -------------------------------
        if token != self._session_token:
            return
        if not self.streaming:
            self._recal_busy = False
            return

        self._recal_busy = False
        self.recal_btn.config(state="normal")

        if error:
            self._set_info(f"Recalibration failed: {error}")
            return

        hist_bars = self._convert_historical_bars(raw_bars)
        if not hist_bars:
            self._set_info("Recalibration failed: the data source returned no usable bars.")
            return

        model = MarkovRegime()
        report = model.calibrate(hist_bars)
        if not report.success:
            self._set_info(f"Recalibration skipped: {report.message}.")
            return

        # Carry the end-of-history belief into the live stream.  Existing live
        # candles keep their old background colours; new bars use the new fit.
        model.reset_state()
        for bar in hist_bars:
            model.update_bar(bar)
        self.regime_model = model
        self._model_calibrated = True
        self._dirty_chart = True
        self._set_model_status("Model: recalibrated", GREEN)
        self._set_info(f"Recalibrated {self._active_symbol}: {report.message}.")

    # ------------------------------------------------------------- live ticks
    def _on_tick_event(self, conn_id: int, req_id: int, price: float,
                       delayed: bool) -> None:
        if conn_id != self._conn_id or not self.streaming:
            return
        if req_id != self._md_req_id:
            return

        completed = self.aggregator.add_tick(price)
        self._latest_price = float(price)
        if delayed and self._badge_text != "● DELAYED":
            self._set_data_badge("● DELAYED", AMBER)
        if completed:
            self._on_bars_completed(completed)
        self._dirty_chart = True

    def _on_bars_completed(self, bars: list[OHLCBar]) -> None:
        for bar in bars:
            self.regime_model.update_bar(bar)
        self._dirty_chart = True

    def _clock_tick(self) -> None:
        if self._closing:
            return
        try:
            if self.streaming and self.aggregator.current is not None:
                completed = self.aggregator.poll()
                if completed:
                    self._on_bars_completed(completed)
        except Exception as exc:
            self._set_info(f"Bar clock error: {exc}")
        finally:
            if not self._closing:
                self._after_clock_id = self.root.after(
                    CLOCK_INTERVAL_MS, self._clock_tick
                )

    # --------------------------------------------------------- Alpaca client
    def connect_alpaca(self) -> None:
        if self.connected or self._connecting:
            return
        try:
            self.source_var.set("Alpaca")
            self.active_source = "Alpaca"
            self._conn_seq += 1
            conn_id = self._conn_seq
            client = AlpacaClient(self.events, conn_id, feed=ALPACA_FEED)
        except AlpacaConfigError as exc:
            message = str(exc)
            self._set_info(message)
            if not self._closing:
                messagebox.showerror("Alpaca keys", message)
            return
        except Exception as exc:
            message = f"Could not initialise Alpaca client: {exc}"
            self._set_info(message)
            if not self._closing:
                messagebox.showerror("Alpaca error", message)
            return

        self.alpaca_client = client
        self._connections_for[conn_id] = "Alpaca"
        self._conn_id = conn_id
        self._connecting = True
        self.connected = False
        self.ib_app = None

        self.connect_btn.config(state="disabled")
        self.disconnect_btn.config(state="normal")
        self.stream_btn.config(state="disabled")
        self.recal_btn.config(state="disabled")
        self.status_indicator.config(text="● CONNECTING", fg=AMBER)
        self._set_data_badge("")
        self._set_info(
            f"Checking Alpaca paper account and market-data access "
            f"({ALPACA_FEED.upper()} feed)..."
        )

        def worker() -> None:
            try:
                client.verify_connection()
            except Exception as exc:
                self.events.put(("alpaca_connect_failed", conn_id, str(exc)))
                return
            self.events.put(("alpaca_connected", conn_id, ALPACA_FEED))

        threading.Thread(
            target=worker,
            daemon=True,
            name=f"alpaca-connect-{conn_id}",
        ).start()

        self._connect_timer_id = self.root.after(
            CONNECT_TIMEOUT_MS, lambda cid=conn_id: self._on_alpaca_connect_timeout(cid)
        )

    def _on_alpaca_connect_timeout(self, conn_id: int) -> None:
        self._connect_timer_id = None
        if (conn_id != self._conn_id or not self._connecting
                or self._connections_for.get(conn_id) != "Alpaca"):
            return
        self._connecting = False
        self.connected = False
        self._conn_id = None
        self.alpaca_client = None
        self._connections_for.pop(conn_id, None)
        self._set_disconnected_ui()
        message = (
            "Timed out contacting Alpaca. Check your internet connection "
            "and try again."
        )
        self._set_info(message)
        if not self._closing:
            messagebox.showerror("Connection failed", message)

    def _on_alpaca_connected(self, conn_id: int, feed) -> None:
        if (conn_id != self._conn_id or not self._connecting
                or self._connections_for.get(conn_id) != "Alpaca"):
            self._connections_for.pop(conn_id, None)
            return
        self._cancel_connect_timer()
        self._connecting = False
        self.connected = True
        self.active_source = "Alpaca"
        self.source_var.set("Alpaca")
        if self.alpaca_client is not None:
            self.alpaca_client.feed = feed or self.alpaca_client.feed
        self._set_connected_ui("Alpaca")

    def _on_alpaca_connect_failed(self, conn_id: int, message: str) -> None:
        if self._connections_for.get(conn_id) != "Alpaca":
            return
        if conn_id != self._conn_id:
            self._connections_for.pop(conn_id, None)
            return
        self._cancel_connect_timer()
        self._stop_stream_internal()
        self._connecting = False
        self.connected = False
        self._conn_id = None
        self.alpaca_client = None
        self._connections_for.pop(conn_id, None)
        self._set_disconnected_ui()
        self._set_info(f"Alpaca connection failed: {message}")
        if not self._closing:
            messagebox.showerror("Alpaca connection failed", message)

    def _on_alpaca_disconnected(self, conn_id: int, reason: str) -> None:
        if self._connections_for.get(conn_id) != "Alpaca":
            return
        if conn_id != self._conn_id:
            return
        self._handle_connection_loss(reason)

    def _on_alpaca_reader_stopped(self, conn_id: int) -> None:
        if self._connections_for.get(conn_id) != "Alpaca":
            return
        if conn_id == self._conn_id and (self.streaming or self._starting):
            self._handle_connection_loss("Alpaca data thread ended.")

    def _on_alpaca_status(self, conn_id: int, message: str) -> None:
        if conn_id != self._conn_id or self._connections_for.get(conn_id) != "Alpaca":
            return
        self._set_info(message)

    def _on_alpaca_stream_ready(self, conn_id: int, token: int) -> None:
        if (conn_id != self._conn_id or token != self._session_token
                or not self._starting):
            return
        self._starting = False
        self.streaming = True
        self.stream_btn.config(
            text="■ Stop Stream", style="Accent.TButton", state="normal"
        )
        self.recal_btn.config(state="normal")
        self.status_indicator.config(
            text=f"● STREAMING {self._active_symbol}", fg=ACCENT_BLUE
        )
        self._update_data_badge()
        self._start_alpaca_market_watch(self._active_symbol)

    # ------------------------------------------------------ Alpaca fallback
    def _start_alpaca_market_watch(self, symbol: str) -> None:
        """Open-hours check + latest-trade polling fallback for IEX's quiet feed."""
        self._stop_alpaca_poll()
        self._alpaca_poll_state = {}
        self._alpaca_poll_stop = threading.Event()
        client = self.alpaca_client
        conn_id = self._conn_id
        token = self._session_token
        if client is None:
            return
        stop_event = self._alpaca_poll_stop

        def worker() -> None:
            clock = client.fetch_clock()
            is_open = bool(clock.get("is_open", False))
            next_open = str(clock.get("next_open", ""))
            self.events.put(
                ("alpaca_market_clock", conn_id, token, is_open, next_open)
            )
            while not stop_event.is_set():
                if is_open:
                    try:
                        fresh = client.poll_stream_once(symbol, self._alpaca_poll_state)
                    except Exception:
                        fresh = None
                    if fresh is not None:
                        price, _ts = fresh
                        self.events.put(
                            ("alpaca_tick", conn_id, "poll", price, "poll")
                        )
                stop_event.wait(ALPACA_POLL_SECONDS)

        self._alpaca_poll_thread = threading.Thread(
            target=worker, daemon=True, name="alpaca-market-watch"
        )
        self._alpaca_poll_thread.start()

    def _stop_alpaca_poll(self) -> None:
        event = getattr(self, "_alpaca_poll_stop", None)
        if event is not None:
            try:
                event.set()
            except Exception:
                pass
        self._alpaca_poll_stop = threading.Event()
        self._alpaca_poll_thread = None
        self._alpaca_poll_state = {}

    def _on_alpaca_market_clock(self, conn_id: int, token: int, is_open: bool,
                                next_open: str) -> None:
        if conn_id != self._conn_id or token != self._session_token:
            return
        self._market_open = is_open
        if is_open:
            self._market_info = ""
            self._set_info(
                f"Market open. Streaming live IEX trades for {self._active_symbol}."
            )
        else:
            self._market_info = next_open
            self._set_info(
                "Market is closed. The chart shows the calibration history; "
                "live bars will start when the market opens (no fake ticks are "
                "generated while closed)."
            )

    def _on_alpaca_ws_ready(self, conn_id: int, token: int) -> None:
        if (conn_id != self._conn_id or token != self._session_token
                or not self.streaming):
            return
        if self._market_open is False:
            return
        prefix = (
            "Live IEX WebSocket connected. Streaming"
            if self._market_open is True
            else "Live IEX WebSocket connected. Waiting for live trades"
        )
        self._set_info(f"{prefix} for {self._active_symbol}.")

    def _on_alpaca_stream_failed(self, conn_id: int, token: int, message: str) -> None:
        if conn_id != self._conn_id or token != self._session_token:
            return
        if self._starting:
            self._fail_start(message)
        else:
            self._set_info(f"Alpaca stream failed: {message}")

    def disconnect_alpaca(self) -> None:
        if (self._conn_id is None and self.alpaca_client is None
                and not self._connecting and not self.connected):
            return
        was_active = self.streaming or self._starting
        self._stop_stream_internal()
        self._cancel_connect_timer()
        conn_id = self._conn_id
        self._conn_id = None
        self.connected = False
        self._connecting = False
        if self.alpaca_client is not None:
            try:
                self.alpaca_client.stop_trade_stream()
            except Exception:
                pass
        self.alpaca_client = None
        if conn_id is not None:
            self._connections_for.pop(conn_id, None)
        self._set_disconnected_ui()
        self._set_info("Disconnected." if not was_active
                       else "Stream stopped and disconnected.")

    def _start_alpaca_history(self, purpose: str, token: int, symbol: str) -> None:
        req_id = self._next_hist_req_id
        self._next_hist_req_id += 1
        self._active_hist[req_id] = (purpose, token)
        client = self.alpaca_client

        def worker() -> None:
            if client is None:
                self.events.put(("alpaca_hist_error", self._conn_id, req_id,
                                 "Not connected to Alpaca."))
                return
            try:
                records = client.fetch_minute_bars(symbol, ALPACA_HISTORY_MINUTES)
            except Exception as exc:
                message = str(exc)
                # Some symbols are only available on the free IEX feed data
                # endpoint even though the stream feed differs; retry once.
                if (client.feed.lower() != "iex"
                        and ("not entitled" in message.lower()
                             or "subscription" in message.lower()
                             or "forbidden" in message.lower())):
                    try:
                        records = client.fetch_minute_bars(
                            symbol, ALPACA_HISTORY_MINUTES, feed="iex"
                        )
                    except Exception as exc2:
                        self.events.put(
                            ("alpaca_hist_error", self._conn_id, req_id, str(exc2))
                        )
                        return
                else:
                    self.events.put(
                        ("alpaca_hist_error", self._conn_id, req_id, message)
                    )
                    return
            self.events.put(("alpaca_hist_done", self._conn_id, req_id, records))

        threading.Thread(
            target=worker, daemon=True, name=f"alpaca-history-{req_id}"
        ).start()
        self._hist_timers[req_id] = self.root.after(
            ALPACA_HISTORY_DURATION_MS,
            lambda rid=req_id: self._on_alpaca_hist_timeout(rid),
        )

    def _on_alpaca_hist_timeout(self, req_id: int) -> None:
        self._hist_timers.pop(req_id, None)
        active = self._active_hist.pop(req_id, None)
        if active is None:
            return
        purpose, token = active
        self._handle_history_result(
            purpose, token, [],
            "Timed out fetching Alpaca historical bars.",
        )

    def _on_alpaca_history_done(self, conn_id: int, req_id: int,
                                records: list[dict]) -> None:
        if conn_id != self._conn_id or self._connections_for.get(conn_id) != "Alpaca":
            return
        active = self._active_hist.pop(req_id, None)
        timer_id = self._hist_timers.pop(req_id, None)
        self._cancel_after(timer_id)
        if active is None:
            return
        purpose, token = active
        records = list(records or [])
        error = None if records else "No historical bars were returned for that symbol."
        self._handle_history_result(purpose, token, records, error)

    def _on_alpaca_history_error(self, conn_id: int, req_id: int,
                                 message: str) -> None:
        if conn_id != self._conn_id or self._connections_for.get(conn_id) != "Alpaca":
            return
        active = self._active_hist.pop(req_id, None)
        timer_id = self._hist_timers.pop(req_id, None)
        self._cancel_after(timer_id)
        if active is None:
            return
        purpose, token = active
        self._handle_history_result(purpose, token, [], message)

    def _start_alpaca_stream(self, symbol: str, token: int) -> None:
        client = self.alpaca_client
        conn_id = self._conn_id
        if client is None or conn_id is None:
            self._fail_start("Not connected to Alpaca.")
            return

        self._start_alpaca_history("start", token, symbol)

    def _begin_alpaca_live(self, symbol: str) -> bool:
        """Called after Alpaca history has been seeded and the model fitted."""
        client = self.alpaca_client
        conn_id = self._conn_id
        token = self._session_token
        if client is None or conn_id is None:
            return False

        req_id = self._md_req_id

        def on_tick(_symbol: str, price: float) -> None:
            self.events.put(("alpaca_tick", conn_id, req_id, price, ALPACA_FEED))

        def on_error(message: str) -> None:
            self.events.put(("alpaca_status", conn_id, message))

        try:
            client.start_trade_stream(
                symbol, on_tick, on_error=on_error, ready_token=token
            )
        except Exception as exc:
            self._fail_start(str(exc))
            return False

        def wait_worker() -> None:
            error = client.wait_for_stream(20.0)
            if error is None:
                self.events.put(("alpaca_stream_ready", conn_id, token))
                return
            self.events.put(("alpaca_stream_failed", conn_id, token, error))

        threading.Thread(target=wait_worker, daemon=True,
                         name=f"alpaca-wait-{self._session_token}").start()
        return True

    def _on_alpaca_tick(self, conn_id: int, req_id, price: float, _source: str) -> None:
        if conn_id != self._conn_id or not self.streaming:
            return
        # WebSocket ticks carry the session's market-data request id; the REST
        # polling fallback uses the sentinel "poll".  Both are valid only for
        # the current stream.
        if req_id != self._md_req_id and req_id != "poll":
            return
        completed = self.aggregator.add_tick(price)
        self._latest_price = float(price)
        if completed:
            self._on_bars_completed(completed)
        self._dirty_chart = True

    # ----------------------------------------------------------- IB messages
    def _on_ib_error(self, conn_id: int, req_id: int, message: str) -> None:
        if self._connections_for.get(conn_id) != "IBKR TWS":
            return
        if conn_id != self._conn_id:
            return
        if self._connecting and not self.connected:
            # TWS often reports a bad port / client-id conflict as an IB error
            # before any valid order id arrives; fail now instead of waiting
            # for the full connect timeout.
            self._on_connect_failed(conn_id, message)
            return
        self._set_info(f"IB error: {message}")

    def _on_ib_notice(self, conn_id: int, req_id: int, code: int, message: str) -> None:
        if self._connections_for.get(conn_id) != "IBKR TWS":
            return
        if conn_id != self._conn_id:
            return
        if code in DELAYED_NOTICE_CODES:
            self._set_info(
                f"IB notice ({code}): {message} "
                "If you do not have a real-time subscription, choose "
                "'Delayed (free)' and restart the stream."
            )
        else:
            self._set_info(f"IB notice ({code}): {message}")

    # ---------------------------------------------------------------- closing
    def on_closing(self) -> None:
        if self._closing:
            return
        self._closing = True

        for attr in ("_after_queue_id", "_after_draw_id", "_after_clock_id",
                     "_connect_timer_id"):
            after_id = getattr(self, attr, None)
            if after_id:
                self._cancel_after(after_id)
                setattr(self, attr, None)
        for timer_id in list(self._hist_timers.values()):
            self._cancel_after(timer_id)
        self._hist_timers.clear()

        self._session_token += 1
        if self.ib_app is not None:
            for req_id in list(self._active_hist):
                try:
                    self.ib_app.cancel_historical_data(req_id)
                except Exception:
                    pass
            if self._md_req_id is not None:
                try:
                    self.ib_app.cancelMktData(self._md_req_id)
                except Exception:
                    pass
        self._active_hist.clear()

        for app in list(self._connections.values()):
            try:
                app.disconnect()
            except Exception:
                pass
        self._connections.clear()
        if self.alpaca_client is not None:
            try:
                self.alpaca_client.stop_trade_stream()
            except Exception:
                pass
        self.alpaca_client = None
        self._connections_for.clear()
        self.ib_app = None
        self._conn_id = None
        self.connected = False
        self.streaming = False

        try:
            plt.close(self.fig)
        except Exception:
            pass
        try:
            self.root.destroy()
        except tk.TclError:
            pass


def main() -> None:
    set_windows_dpi_awareness()
    root = tk.Tk()
    app = LiveMarketDashboard(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()


if __name__ == "__main__":
    main()
