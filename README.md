# Market Regime Dashboard

A dark-themed desktop dashboard that streams live OHLC bars and classifies the
market's volatility regime with a 3-state hidden Markov model.

Live trades are bucketed into 5-second candles. Each completed bar updates a
Bayesian filter over three hidden volatility states (LOW / MED / HIGH), and the
chart shows both the current regime and the model's probabilities for all three.

Two data sources work out of the box:

- **Alpaca** (default) — free paper account, no TWS needed, IEX feed.
- **IBKR TWS** — Interactive Brokers TWS/Gateway, delayed or real-time feed.

<!-- Add a screenshot at docs/screenshot.png, then replace this comment with:
     ![Market Regime Dashboard screenshot](docs/screenshot.png) -->

---

## Features

- Live **5-second OHLC candlesticks** with wicks, bodies, and a last-price line.
- **3-state Markov regime filter**: sticky transition matrix + log-normal
  emissions, updated by Bayesian filtering on every completed bar.
- **Regime probabilities** shown live in the stats strip
  (`LOW 78% · MED 19% · HIGH 3%`).
- **EM / Baum–Welch calibration** on recent history; historical bars seed the
  chart so there is context the moment a stream starts.
- **Recalibrate** button to refit the model from fresh history while streaming.
- **Responsive UI**: network work runs on background threads, so Tkinter never
  freezes; errors and status appear in the footer instead of a console.
- **Dark theme**, regime legend, confidence in the chart title, dynamic price
  precision, font fallbacks, and Windows DPI awareness.
- **Reproducible launcher**: one command creates a local `.venv` and installs
  exact pinned versions.

---

## Quick start

### 1. Python

Python **3.10+** on `PATH` (the lock file was generated with Python 3.15.3 on
Windows).

### 2. Get free Alpaca paper keys

1. Create a free account at <https://app.alpaca.markets/signup> and open the
   **Paper** account.
2. Go to **API Keys → Generate New Key**; copy the Key ID and Secret Key.
3. Create the file `.env` in the repository root, next to this README:

```dotenv
ALPACA_API_KEY=PK...
ALPACA_SECRET_KEY=...
```

Environment variables with the same names also work and take precedence. Keys
are never printed or shown in the UI. `.env` is git-ignored; `.env.example`
shows the expected format.

### 3. Run

From the repository root (the folder containing this README and `run.ps1`):

```powershell
powershell -ExecutionPolicy Bypass -File .\run.ps1
```

The launcher creates `.venv/`, installs the exact versions in
`requirements-lock.txt`, and starts the app. Later launches reuse the same
environment.

| Flag | Effect |
|---|---|
| `-SkipInstall` | Skip the dependency check and launch with the existing `.venv` |
| `-Recreate` | Delete `.venv` and rebuild it from scratch |

Manual run, if you prefer your own Python environment:

```powershell
python -m pip install -r requirements-lock.txt
python app.py
```

### 4. Use it

1. Leave **Source** on `Alpaca` (or switch to `IBKR TWS`).
2. Click **Connect**.
3. Enter a symbol (`AAPL`, `SPY`, `NVDA`, …).
4. Click **▶ Start Stream**.

The dashboard fetches recent history, calibrates the regime model, seeds the
chart, then streams live trades. **⟳ Recalibrate** refits the model while
streaming. Outside US market hours the chart shows the calibration history and
the app does not invent fake live bars.

---

## How it works

```
Trades (WebSocket / IB ticks)
        │
        ▼
  BarAggregator      wall-clock-aligned 5-second OHLC buckets
        │  completed bars
        ▼
  MarkovRegime       log-space forward filter + EM calibration
        │  regime + posterior probabilities
        ▼
  Tkinter + matplotlib dashboard
```

### The model in one paragraph

The market is assumed to be in one of three hidden volatility states
(LOW / MED / HIGH). Each completed bar's volatility — `(high − low) / close` —
is treated as a draw from a state-specific **log-normal** distribution. The
states follow a 3×3 **Markov transition matrix** that encodes stickiness:
calm periods tend to stay calm and volatile periods tend to stay volatile.
Given a new bar's volatility, a Bayesian **forward filter** updates the belief
over the three states; the strongest state is the displayed regime, and the
full belief vector is shown as regime probabilities.

Calibration uses **Baum–Welch / EM**, initialised from deterministic 1-D
k-means on log-volatility. Zero-volatility bars are treated as missing
observations: they advance the Markov chain, contribute no emission
likelihood, and never become a fourth state. Inference is done in log space so
an extreme volatility shock cannot underflow the likelihoods.

> This is a descriptive volatility-regime filter, not a trading strategy or a
> price prediction. It describes what kind of market the data resembles right
> now; it does not promise what happens next.

---

## Data sources

### Alpaca (default, free paper account)

- Account check against the paper API.
- History: last **7 days of 1-minute IEX bars** (free-tier Alpaca has no
  5-second REST history). All bars fit the model; the last 60 seed the chart.
- Live: WebSocket at `wss://stream.data.alpaca.markets/v2/iex`, subscribed to
  trades for the selected symbol, bucketed into 5-second bars.
- If the WebSocket is silent during market hours, a REST poll for the latest
  trade every 3 seconds fills the gap.
- Outside market hours it reads Alpaca's market clock and shows the calibration
  history instead of stale ticks.

### IBKR TWS (optional)

1. Start TWS or IB Gateway and enable **API → Enable ActiveX and Socket Clients**.
2. Ports: `7497` paper TWS, `7496` live TWS, `4002` paper Gateway, `4001` live Gateway.
3. Set **Source** to `IBKR TWS`, click **Connect**.
4. **Data**: `Delayed (free)` uses `reqMarketDataType(3)`; `Real-time` uses
   `reqMarketDataType(1)` and requires a subscription.

---

## Project layout

```
.
├── README.md
├── LICENSE
├── .gitignore
├── .env.example
├── pyproject.toml
├── requirements-lock.txt
├── run.ps1
├── app.py                 Tkinter + matplotlib dashboard (entry point)
├── model.py               OHLCBar, BarAggregator, MarkovRegime (NumPy only)
├── ib_client.py           IB callbacks → queue events, history storage
├── alpaca_client.py       Alpaca REST history + WebSocket trades
└── tests/
    ├── __init__.py
    └── test_model.py      20 unit tests for model and bar logic
```

`model.py` has no Tk, matplotlib, or broker imports, so it can be tested and
reused on its own.

---

## Development

### Tests

From the repository root:

```powershell
python -m unittest discover -s tests -t . -v
```

Twenty deterministic tests cover the bar aggregator, forward–backward
correctness against brute-force path enumeration, EM recovery of synthetic
three-regime data, zero-volatility handling, underflow safety, and edge cases.

### Editable install

```powershell
python -m pip install -e ".[dev]"
market-regime-dashboard
```

### Reproducibility

- `requirements-lock.txt` pins every dependency and sub-dependency to an exact
  version.
- `run.ps1` keeps a project-local `.venv/` (ignored by Git).
- Tests use fixed seeds. Live prices are not reproducible, of course — the
  software is.

---

## Security

- `ALPACA_API_KEY` / `ALPACA_SECRET_KEY` live only in `.env` or environment
  variables; `.env` is git-ignored and never logged.
- Delayed vs. real-time data is always shown in the status badge.

## License

Apache2.0 — see [LICENSE](LICENSE).
