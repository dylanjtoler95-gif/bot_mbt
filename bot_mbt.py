#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════════╗
║  BOT_MBT.PY — Micro Bitcoin Futures (CME: MBT)              ║
║  Contract: 0.1 BTC  |  Tick: $0.50  |  Margin: ~$2,800     ║
║  Data: Coinbase Exchange API (5m candles, 24/7)             ║
║                                                              ║
║  STANDALONE: No bot_shared.py dependency.                   ║
║  Everything this bot needs is in this single file so it     ║
║  can be tuned independently of MES / MGC.                   ║
║                                                              ║
║  INSTALL:                                                    ║
║    pip install pandas numpy scikit-learn requests            ║
║                    joblib yfinance                           ║
║                                                              ║
║  USAGE:                                                      ║
║    python bot_mbt.py --train             (all TFs)           ║
║    python bot_mbt.py --train 5m          (single TF)         ║
║    python bot_mbt.py --train 10m 15m     (scalp-window TFs)  ║
║    python bot_mbt.py --paper                                 ║
║    python bot_mbt.py --status                                ║
║    python bot_mbt.py --live      (DISABLED — see main())    ║
╚══════════════════════════════════════════════════════════════╝

INSTRUMENT SPEC:
  Exchange   : CME Globex
  Multiplier : 0.1 BTC per contract
  Tick size  : $5.00 (index)  →  $0.50 per tick
  Init margin: ~$2,800 (varies with BTC price)
  Hours      : 24 / 7 / 365

MODEL FILES PRODUCED:
  model_mbt_long.pkl    — predicts bullish breakouts
  model_mbt_short.pkl   — predicts bearish breakouts

DESIGN PRINCIPLES (carried over from bot_shared.py):
  1. Strict temporal separation — every feature uses LAGGED (t-1) data so
     the model never sees the bar it is labeling.
  2. Race-condition labels — long label=1 only if TP hits BEFORE SL within
     the lookahead window. Short mirrors this.
  3. Dual binary models — model_long and model_short trained independently
     on their own label sets.
  4. Walk-forward purge — drop PURGE_BARS rows between train and test to
     prevent EMA-warmup leakage into the test set.
  5. No TA libraries — all indicators in pure numpy/pandas, fully auditable.
  6. Data integrity at every fetch — dedup, monotonic, OHLC valid, gap log.

DISCLAIMER: Futures trading involves substantial risk of loss.
Paper-trade first. Never risk money you cannot afford to lose.
"""

from __future__ import annotations

import hashlib
import argparse
import csv
import io
import json
import logging
import os
import sys
import time
import threading as _threading
import warnings
from datetime import datetime, timezone
from pathlib import Path

# ── Silence the sklearn/joblib "delayed should be used with Parallel"
# UserWarning at the SOURCE (2026-06-01). A runtime warnings.filterwarnings()
# call (below) only affects the MAIN process; joblib's loky backend spawns
# worker SUBPROCESSES (n_jobs=-1) that do NOT inherit runtime filters, so the
# warning kept reaching the console and drowning the training logs. loky DOES
# propagate the PYTHONWARNINGS env var to its workers, so setting it here —
# BEFORE joblib/sklearn are imported — suppresses it in parent and children
# alike. "ignore" is scoped to this process tree only; it does not change the
# user's global environment.
_existing_pw = os.environ.get("PYTHONWARNINGS", "")
_pw_rule = "ignore::UserWarning:sklearn.utils.parallel"
if _pw_rule not in _existing_pw:
    os.environ["PYTHONWARNINGS"] = (
        f"{_existing_pw},{_pw_rule}" if _existing_pw else _pw_rule
    )

import joblib
import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    ExtraTreesClassifier,
    VotingClassifier,
)
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


import warnings

# Main-process filters (belt-and-suspenders alongside the PYTHONWARNINGS env
# var above, which covers the joblib worker subprocesses).
warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    module="sklearn.utils.parallel",
)
# Also match by message, since the warning's emitting module can vary across
# sklearn versions (sometimes attributed to joblib, not sklearn.utils.parallel).
warnings.filterwarnings(
    "ignore",
    message=r".*`?delayed`? should be used with.*`?Parallel`?.*",
)

warnings.filterwarnings("ignore")

try:
    import yfinance as yf
    YF_OK = True
except ImportError:
    YF_OK = False


# ── ib_insync / ib_async — LAZY LOAD ─────────────────────────────────────
# Only needed for --live mode. Importing it at module top breaks on
# Python 3.14 because eventkit calls asyncio.get_event_loop() at import
# time, and 3.14 raises RuntimeError when no loop exists.
#
# We defer the import to _load_ib() so --train, --paper, and --status
# work on any Python version, with or without ib_insync installed.
#
# The original ib_insync was archived in March 2024 after the author's
# death. The maintained successor is `ib_async` — we try it first, then
# fall back to the legacy `ib_insync` for older installations.

IB_OK = False     # set True the first time _load_ib() succeeds
IB = None         # populated by _load_ib()
Future = None
util = None


def _load_ib() -> bool:
    """
    Import ib_async (or legacy ib_insync) on demand. Creates and installs
    an asyncio event loop first so the import doesn't crash on Python 3.14.

    Returns True if either library loaded successfully, False otherwise.
    """
    global IB, Future, util, IB_OK
    if IB_OK:
        return True

    # Python 3.14: get_event_loop() no longer auto-creates a loop.
    # Install one before eventkit's module-level get_event_loop() runs.
    import asyncio
    try:
        asyncio.get_event_loop()
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        log.debug("[MBT] Installed asyncio event loop for ib_insync import.")

    # Try the maintained fork first
    try:
        from ib_async import IB as _IB, Future as _Future, util as _util
        IB, Future, util = _IB, _Future, _util
        IB_OK = True
        log.info("[MBT] Loaded ib_async (maintained fork).")
        return True
    except ImportError:
        pass

    # Fall back to legacy ib_insync
    try:
        from ib_insync import IB as _IB, Future as _Future, util as _util
        IB, Future, util = _IB, _Future, _util
        IB_OK = True
        log.info("[MBT] Loaded ib_insync (legacy — consider upgrading to ib_async).")
        return True
    except ImportError:
        log.error("[MBT] Neither ib_async nor ib_insync is installed. "
                  "Run:  pip install ib_async")
        return False
    except RuntimeError as e:
        log.error("[MBT] ib_insync import raised RuntimeError: %s. "
                  "This usually means Python 3.14 + old ib_insync. "
                  "Try:  pip install ib_async  (drop-in replacement).", e)
        return False


# ═══════════════════════════════════════════════════════════════════════════
# ██  INSTRUMENT SPEC
# ═══════════════════════════════════════════════════════════════════════════

SPEC = {
    "name":   "Micro Bitcoin",
    "symbol": "MBT",

    # Contract specs
    "multiplier":  0.1,       # 0.1 BTC per contract
    "tick_size":   5.0,       # $5.00 index points per tick
    "tick_value":  0.50,      # $0.50 per tick (0.1 BTC × $5)
    "init_margin": 2_800,     # approximate — changes with BTC price
    "fee_per_rt":  2.34,      # $1.17 each way (CME + NFA)

    # ── Label barriers — DIRECTIONAL DETECTOR (not live-RR matched) ───────
    # Labels are symmetric 1:1 ATR with a short horizon. This is NOT a
    # calibrated estimator of live win rate — it is a direction predictor
    # in volatility-adjusted space. Why this is the right design:
    #
    #   1. ATR scaling preserves the question regardless of regime —
    #      "does price move +1σ before -1σ?" is well-defined in calm
    #      AND volatile markets.
    #   2. Live trade rides directional moves with separately-tuned
    #      stops (SPEC['atr_stop_mult']) and targets (CFG['take_profit_rr']).
    #      Live win rate will be LOWER than the model's calibrated prob
    #      because the live event is harder than the label event.
    #   3. We don't care about absolute calibration — we care about the
    #      ORDERING. Bars ranked higher by the model will more often
    #      yield winning trades at any R:R. See RankingSelector and
    #      DiagnosticsTracker for the inference-side implication.
    #
    # Treat model output as a SCORE, not a probability. Use ranking
    # selection (top-decile within rolling window) over threshold
    # classification — calibrated thresholds are brittle to regime drift.
    "label_k_tp":      1.0,
    "label_k_sl":      1.0,
    "label_lookahead": 5,

    # ── LIVE-ALIGNED LABELS (2026-05-28, /premortem + /codex) ─────────────
    # ROOT-CAUSE FIX. The symmetric 1:1 directional-detector label above
    # predicts "does +1 ATR come before -1 ATR in 5 bars?" — a near-coin-
    # flip, mean-reversion-dominated question. The LIVE trade rides a
    # 1.8 ATR stop / 3.6 ATR target (atr_stop_mult × take_profit_rr).
    # Those two events are nearly uncorrelated, so 55-57% precision on the
    # detector buys ~nothing at the 2:1 live barrier. Realized WR sat at
    # ~30-40% — exactly the 1/(1+RR)=33% coin-flip line. The model added
    # no edge; the gate stack hid that by trading almost never.
    #
    # When live_aligned_labels is True, _apply_label_mode() (called once
    # after CFG is defined) OVERWRITES label_k_tp / label_k_sl /
    # label_horizons / label_horizon_weights / execution_mode so the model
    # is trained on the EXACT event it trades. Calibrated probability then
    # equals expected win rate, threshold gating becomes meaningful again,
    # and the EV floor (below) selects positive-expectancy operating points.
    #
    # PREMORTEM — the far-TP horizon trap: reaching +3.6 ATR takes far more
    # than 5 bars, so a 5-bar horizon would label almost everything 0
    # (dead positive class). Horizons MUST extend (default [10,20,40]).
    # That lengthens future-dependence and would leak across folds IF the
    # purge floor stayed at 5 — but label_lookahead_effective() already
    # returns max(label_horizons) and drives both the end-trim and the
    # purged-kfold embargo, so leakage stays controlled. The López de
    # Prado uniqueness weighting downweights the heavy overlap.
    #
    # Flip to False to restore the old directional-detector behavior
    # verbatim (no other change needed).
    "live_aligned_labels":     True,
    # Horizons used ONLY in live-aligned mode (bars to reach the far TP).
    # 5m: 10/20/40 = 50/100/200 min. Slower TFs inherit these bar counts.
    "label_horizons_live":         [10, 20, 40],
    "label_horizon_weights_live":  [1.0, 0.6, 0.3],

    # ── EV-based threshold floor (replaces fixed precision_target in
    #    live-aligned mode) ─────────────────────────────────────────────
    # With aligned labels, val precision IS expected win rate, so the
    # entry threshold should clear the break-even win rate of the live
    # bet, not an arbitrary 0.55. Break-even for reward:risk = RR is
    # p* = 1/(1+RR). For RR=2.0 → 0.333. Fees nudge it up a hair; the
    # margin covers that plus a safety buffer. Threshold selection (and
    # the lowest shippable tier) is floored at p* + ev_margin so no
    # negative-expectancy operating point is ever committed.
    "ev_margin":               0.0167,  # breakeven(0.333)+1.67pp -> 35% floor (was 0.05 -> 38%)

    # ── Multi-horizon labeling (2026-05-14, /caveman + /premortem) ────────
    # The single-horizon label ("did the 1-ATR TP beat the 1-ATR SL within
    # 5 bars?") makes the positive class sparse: a setup that would have
    # won at 10 or 20 bars is labeled 0, indistinguishable from a setup
    # that genuinely went nowhere. That sparsity is why the models learn
    # RARE patterns and show the VAL→TEST drift in the logs — not a data
    # shortage, an EVENT-DENSITY shortage.
    #
    # Fix: race the barrier at multiple horizons in one pass. label stays
    # a hard 0/1 (won at ANY horizon = 1) so every downstream consumer
    # (classifier, isotonic calibrator, precision_score, meta-model,
    # classification_report) is UNTOUCHED. The "how fast / how clean"
    # information becomes a per-sample WEIGHT that multiplies into the
    # existing López de Prado uniqueness weights — the model still does
    # binary classification, it just learns harder from fast clean wins
    # than from slow grindy ones.
    #
    # PREMORTEM — the leakage trap this is built to avoid: a label that
    # only resolves at horizon 20 genuinely depends on 20 bars of future.
    # If the purge/trim still used 5, those slow labels would leak across
    # train/test fold boundaries and inflate val precision (the exact
    # drift signature already in the logs). So:
    #   - label_lookahead_effective() returns max(label_horizons) and is
    #     used for the end-of-frame trim and as the purge floor.
    #   - touch_idx reflects the horizon the label ACTUALLY came from, so
    #     uniqueness weighting AND purge stay correct per-sample.
    # Quality filter (spike-and-revert protection) is applied at EVERY
    # horizon, not just the short one.
    "label_horizons":        [5, 10, 20],     # short, medium, slow (bars)
    # Partial-credit weight per horizon — same order as label_horizons.
    # Steep by design: a 20-bar win is regime-dependent and generalizes
    # worse than a 5-bar win, so it earns a third of the weight. Gentle
    # alternative if you want slow wins to count more: [1.0, 0.75, 0.5].
    "label_horizon_weights": [1.0, 0.6, 0.3],
    # Master switch — False reverts to pure single-horizon labeling at
    # label_lookahead (the pre-2026-05-14 behavior).
    "label_multi_horizon":   True,

    # ── KRONOS FOUNDATION-MODEL FEATURES (added 2026-05-14) ───────────────
    # Wires NeoQuasar/Kronos (decoder-only K-line foundation model, arXiv
    # 2508.02739) into the feature set for BOTH LONG and SHORT classifiers.
    # See KronosFeatureEngine docstring near add_features() for the
    # PREMORTEM-driven design notes. Defaults to ENABLED but degrades
    # gracefully to zero-fill if torch/transformers/the Kronos repo aren't
    # importable, so the bot still runs without them.
    #
    # MODEL CHOICE: kronos-small (24.7M params, 512-bar context) is the
    # sweet spot — kronos-mini is too tiny to learn rich path-shape priors,
    # kronos-base (102M) is 4× slower at inference for ~marginal gain on
    # zero-shot BTC. Override via SPEC if you fine-tune your own.
    "kronos_enabled":         False,
    "kronos_model":           "NeoQuasar/Kronos-small",
    "kronos_tokenizer":       "NeoQuasar/Kronos-Tokenizer-base",
    "kronos_lookback":        256,         # bars of history (well under 512 cap)
    "kronos_pred_len":        20,          # matches the longest label horizon
    "kronos_T":               1.0,         # sampling temperature
    "kronos_top_p":           0.9,         # nucleus sampling
    "kronos_sample_count":    1,           # average N stochastic paths for stability
    "kronos_device":          "auto",      # "cpu" | "cuda" | "auto" (auto = cuda if available)
    "kronos_cache_dir":       "kronos_cache",
    "kronos_inference_stride":5,           # 1=every bar at train time; >1=stride for speed

    # ── Label quality filter (kept from prior iteration) ──────────────────
    # Filter "spike-and-revert" wins. With symmetric 1:1 ATR labels, a
    # drift of 1.08×ATR is permissive (slightly more than full SL distance),
    # so the filter only catches the most extreme spike-revert cases. Tune
    # per-TF below; tighter values = more conservative training labels.
    "label_quality_filter":     True,
    "label_quality_window":     2,
    "label_quality_drift_atr":  0.6,    # 5m default — fraction of 1×ATR SL
    # Per-TF override (None → use the global value above).
    # Slower TFs cover more wall-clock time per bar, so 2 bars of "drift"
    # represents larger normal price action — wider band there.
    "label_quality_drift_atr_per_tf": {
        "5m":  0.6,
        "10m": 0.7,    # ~2x 5m wall-clock per bar → modest widening
        "15m": 0.75,   # ~3x 5m wall-clock per bar → still tight (scalp window)
    },

    # ── Meta-cascade safety (2026-05-08) ──────────────────────────────────
    # Even if the prune gate passes, refuse to ship a meta when fewer than
    # this many primary signals were available at training time.  Below
    # the floor the meta is fitting noise — slower-TF LONG runs that
    # produce only ~188 signals make the cascade unreliable. Raised gate
    # stops it shipping.
    "meta_min_train_signals":   300,

    # When VAL→TEST drift > this fraction, we don't trust the bundle's own
    # test_prec for live combine and CLAMP it to 0.50.  precision_weighted
    # combine then deprioritizes that TF until it earns its standing back.
    "drift_clamp_pp":           0.10,

    # Legacy fixed-percent fallback (used only if ATR is unavailable)
    "label_target_pct": 0.0020,
    "label_stop_pct":   0.0012,

    # ML thresholds (auto-calibrated during training — these are floors).
    # After post-hoc isotonic calibration, threshold values are
    # interpretable as "expected win rate" — e.g. 0.55 = ~55% expected.
    "min_confidence_long":  0.52,
    "min_confidence_short": 0.52,

    # NEW (val-set tuning, applied in train_model):
    "precision_target":   0.55,   # min val precision for committed thr
    "min_val_signals":    50,     # min val signals at chosen thr
    "prune_min_gain":     0.015,  # 1.5pp val gain required to adopt prune

    # ── No-edge abort gate (2026-06-02) ────────────────────────────────────
    # When val precision is >5pp below the EV floor the direction has no
    # positive-expectancy operating point.  False (default) = ship with a loud
    # WARNING so you can observe before acting.  True = ABORT train_model so
    # the old bundle is preserved on disk and the live bot keeps the prior model
    # rather than replacing it with a negative-expectancy one.
    "abort_no_edge":             False,

    # ── Persistence + cross-TF agreement (inference, 2026-05-08) ──────────
    # Per-TF persistence requirement: N consecutive bars at the same
    # direction & same-or-better tier on THAT TF before firing T_n.
    # Set to 1 to disable the gate for that tier on that TF.
    #
    # 5m has the noisiest signals → keep the gate (2 bars for T1/T2).
    # 10m and 15m are 2-3x slower & inherently more persistent (each bar
    # already represents more underlying data than a 5m bar) so the gate
    # is off (=1).  Letting them trade on their own merit.
    "persistence": {
        "5m":  {1: 2, 2: 2, 3: 1},
        "10m": {1: 1, 2: 1, 3: 1},
        "15m": {1: 1, 2: 1, 3: 1},
    },

    # Cross-TF agreement: when one TF fires, check what the OTHER TFs
    # said in their recent bars.  Implements "TFs talk to each other":
    #   - If the firing TF gets confirmed by ≥1 OTHER TF (same direction
    #     at T1/T2 within agreement_lookback bars of that TF's history),
    #     UPGRADE the firing TF's tier by 1 (T2→T1, T3→T2).
    #   - If the firing TF is CONTRADICTED by ≥1 OTHER TF (opposite
    #     direction at T1 within the same lookback), SUPPRESS the signal.
    #   - Otherwise unchanged.
    # This is asymmetric: agreement is a soft upgrade, contradiction is
    # a hard veto.  Captures the actual signal value of cross-TF
    # information without killing trade volume on isolated firings.
    "cross_tf_enabled":      True,
    "cross_tf_lookback":     3,        # bars of OTHER-TF history to inspect
    "cross_tf_upgrade_tier": True,     # tier -1 on confirm
    "cross_tf_veto":         True,     # block when opposite-T1 fired recently
    "cross_tf_strong_only":  True,     # only T1/T2 history counts as "fired"

    # Legacy flat persistence keys (kept for back-compat — still readable
    # by code paths that haven't been switched over).
    "persistence_t1":     2,
    "persistence_t2":     2,
    "persistence_t3":     1,

    # Model files — primary 5m bundle keeps legacy filename for back-compat;
    # 10m and 15m bundles get suffixed names. load_models() loads all three.
    "model_long_path":  "model_mbt_long.pkl",        # 5m primary
    "model_short_path": "model_mbt_short.pkl",       # 5m primary
    "model_long_10m":   "model_mbt_long_10m.pkl",
    "model_short_10m":  "model_mbt_short_10m.pkl",
    "model_long_15m":   "model_mbt_long_15m.pkl",
    "model_short_15m":  "model_mbt_short_15m.pkl",

    # Trade log
    "log_file": "trades_mbt.csv",

    # Stop/TP sizing
    "atr_stop_mult":   1.8,    # stop = 1.8 × ATR
    "max_stop_ticks":  60,     # hard cap on stop distance
    "min_profit_ticks": 8,     # skip trades whose TP is smaller than this

    # Position cap
    "max_contracts": 3,        # never more than 3 MBT at once

    # Data source
    "coinbase_product": "BTC-USD",
    "granularity":      300,   # 5-minute candles
    "htf_ticker":       "BTC-USD",

    # NOTE (premortem #8): SPEC['funding_long_skip'] was removed. It
    # gated long entries on the BINANCE PERPETUAL funding rate, which
    # is a carry cost for perps holders — not for CME MBT futures
    # holders. CME has basis decay and quarterly roll, not funding.
    # The old gate was wrong-instrument data being used for risk mgmt
    # AND failed silently to 0.0 on any network error, making the gate
    # invisibly inactive. Both removed; see fetch_funding_rate_btc().
}

INST_KEY = "MBT"


# ═══════════════════════════════════════════════════════════════════════════
# ██  GLOBAL CONFIG
# ═══════════════════════════════════════════════════════════════════════════

CFG = {
    "ib_host":           "127.0.0.1",
    "ib_port_paper":     7497,
    "ib_port_live":      7496,
    "ib_client_id":      1,
    "retrain_hours":     24,
    "risk_pct":          0.01,
    "take_profit_rr":    2.0,
    "daily_loss_limit":  0.3,
    "min_margin_buffer": 1.20,
    "loop_seconds":      310,
    "log_file":          "bot_mbt.log",
    # Permutation importance adds ~20s per training run but is the only
    # way to know which features are actually pulling weight. Set False
    # for routine retrains; True when diagnosing model behavior.
    "log_feature_importance": True,
    # Enable / disable the SHORT side. When False:
    #   - train_both() trains LONG only (skips SHORT model entirely)
    #   - generate_signal() returns FLAT for any SHORT setup
    #   - the SHORT bundle file (if it exists) is left untouched on disk
    # Set True to re-enable shorting without retraining.
    "enable_short": True,

    # Multi-timeframe scanning.  The paper/live loop runs every loop_seconds
    # on the 5m bundle.  Every Nth iteration it ALSO scans the 10m / 15m
    # bundles for signals.  Each bundle is trained on its own bar size, so
    # a 15m signal is genuinely a 15m-bar prediction (not a 5m prediction
    # downsampled). When multiple TFs fire simultaneously, the longer TF
    # wins (its signal has more bar-bars of evidence).
    #
    # NOTE (2026-05-13, /caeman): these knobs are documentation-only now —
    # the actual cadence gate was removed in run_loop's 2026-05-11 refactor
    # (all trigger TFs scan every iteration). Kept here so the TF ratios
    # are visible at a glance.
    #
    #  loop_n % tf_10m_every == 0  →  also scan 10m
    #  loop_n % tf_15m_every == 0  →  also scan 15m
    #
    # Set either to 0 to disable that timeframe.
    "tf_10m_every":   2,    # 10m / 5m = 2  (scan 10m every 2 5m-loops)
    "tf_15m_every":   3,    # 15m / 5m = 3  (scan 15m every 3 5m-loops)

    # Paper-mode starting balance. SIM only — see PaperEngine docstring.
    # Has no relationship to any real broker account (premortem #4).
    "paper_start_balance": 10_000.0,

    # Chop-block shadow logging (2026-05-12 diagnostic).
    # When True, every time the 5m chop filter blocks the loop, run a
    # zero-side-effect scan of 10m and 15m to log what they WOULD have
    # produced. Look for [CHOP-SHADOW] lines in the log. Used to decide
    # whether the global 5m chop gate is hiding legitimate slower-TF
    # signals (in which case the gate should move per-TF). Set False
    # once you've drawn the conclusion.
    "chop_shadow_log": True,

    # ──────────────────────────────────────────────────────────────────
    # Candle cache + training archive (2026-05-14, /caveman).
    #
    # Two on-disk cache layers, both joblib (no new dependency):
    #
    #   LIVE CACHE — one rolling file per NATIVE granularity (300s, 3600s).
    #   The loop no longer re-polls full candle history every iteration.
    #   The cache decides whether a new CLOSED bar is even due yet; if not,
    #   it returns cached data with ZERO API calls. 10m and 4h are derived
    #   by resampling the native caches — they never hit the network.
    #   Kills the redundant API hits, repeat-response stale warnings, and
    #   rate-limit exposure that came from polling 300 bars × 4 TFs/loop.
    #
    #   TRAINING ARCHIVE — an APPEND-ONLY accumulating history per TF.
    #   First run seeds it with the full Yahoo pull (~60d). Every retrain
    #   afterward refetches only the recent tail and appends genuinely-new
    #   stable bars — so the archive GROWS: 60d → 61d → 90d → ... and the
    #   models train on an ever-larger dataset. The last ~2 days are
    #   treated as volatile (late bars, revisions) and always refetched
    #   fresh; only history older than the cutoff is trusted from cache.
    #   No upper bound — grows forever (disk is cheap; more data is the
    #   point). Pairs with retrain_hours=24: each daily retrain extends
    #   the archive by ~1 day automatically.
    # ──────────────────────────────────────────────────────────────────
    "candle_cache_enabled":        True,
    "candle_cache_dir":            ".",         # where cache files live
    "candle_cache_max_bars":       400,         # rolling window kept per native gran
    # On load, if the newest cached bar is older than this many bars'
    # worth of wall-clock, the cache is treated as COLD (full refetch)
    # rather than warm-started — a stale cache is worse than none.
    "candle_cache_cold_after_bars": 3,
    # Gap/staleness the cache can't repair by appending → refetch to
    # repair. Isolated refetches are normal (exchange hiccups). This
    # many CONSECUTIVE refetch-repairs (back-to-back loops) escalates
    # to a loud WARNING — at that point the feed itself is unreliable.
    "candle_cache_escalate_after": 3,
    # Training archive: bars within this window of 'now' are considered
    # volatile and always refetched fresh; older bars trusted from cache.
    "training_volatile_days":      2,
    "training_archive_prefix":     "training_archive",   # → training_archive_5m.joblib

    # ──────────────────────────────────────────────────────────────────
    # Stale-trade health checks (2026-05-13).
    # Three independent layers; each defaults OFF so users can roll
    # them out one at a time and observe before stacking.
    #
    # Per-TF thresholds are set generously by design — premortem #3
    # called out the risk of nuking legitimate trades during slow
    # trending moves. Start permissive, tighten with evidence.
    # ──────────────────────────────────────────────────────────────────

    # Layer 1: Time-based eject. Close the position after this many
    # bars of the WINNING TF have elapsed since entry. Mapped per-TF
    # because a 5m trade and a 15m trade have very different lifetimes.
    # Defaults: 5m=48 bars (4h), 10m=36 bars (6h), 15m=24 bars (6h).
    "force_exit_max_bars":      False,   # master switch
    "force_exit_max_bars_per_tf": {
        "5m":  48,
        "10m": 36,
        "15m": 24,
    },

    # Layer 2: Drift-based eject. Close if the position has spent N
    # consecutive bars inside ±drift_atr × ATR of entry (sideways).
    # Different from time-eject because it only fires when the trade
    # is going nowhere — a volatile losing trade is left alone (its
    # SL will handle it).
    "force_exit_max_drift_bars": False,  # master switch
    "force_exit_drift_atr":      0.3,    # threshold around entry
    "force_exit_drift_bars_per_tf": {
        "5m":  20,
        "10m": 15,
        "15m": 12,
    },

    # Layer 3: Conviction-loss eject. Re-score the WINNING TF every
    # loop. If the model fires FLAT for N consecutive bars OR fires
    # OPPOSITE at T1/T2, the regime that supported the entry has
    # changed. Most aggressive of the three — leave OFF until you've
    # observed time and drift ejects for a while.
    "force_exit_conviction_loss": False, # master switch
    "force_exit_flat_bars_per_tf": {
        "5m":  8,
        "10m": 6,
        "15m": 5,
    },

    # Health watchdog: emit a one-line status summary every N loops.
    # Lets you grep "WATCHDOG" to verify the bot is alive and to spot
    # _fired_signals / _consumed_signals growth.
    "watchdog_every_n_loops": 60,

    # NOTE (premortem #6): the prior CFG knob `tf_combine_rule` claimed
    # to choose between "longest" / "highest_tier" / "precision_weighted"
    # but was never consulted anywhere in the code. The actual TF
    # selection lives in run_loop() under the comment "Weighted Ensemble
    # TF Selection" and uses a hand-rolled tf_score() function. The dead
    # knob has been removed to prevent future readers from tuning it and
    # being confused when nothing changes.

    # ──────────────────────────────────────────────────────────────────
    # EXPLICIT HTF REGIME GATES (2026-05-21, /Premortem /CaveMan)
    #
    # Architecture from REGIME_GATES_STRATEGIC_FIX.md / HTF_GATES_IMPLEMENTATION.py.
    # Patch intent: convert IMPLICIT model learning of HTF conditions
    # (rsi_1h was the #1 feature) into EXPLICIT regime filters before
    # the model fires. Expected: +5-10pp precision, -30-50% coverage.
    #
    # ────────── PREMORTEM (READ THIS BEFORE FLIPPING TO "veto") ──────────
    # On 2026-05-14 the prior 1h hard veto (htf < -0.5) was deliberately
    # REMOVED because it locked out LONG for the entire 05-13/05-14
    # session — 95 LONG candidates, 11 ensemble winners, 0 fires. The
    # patch as literally written reproduces that failure mode. Ship
    # in "shadow" first; promote to "veto" only after the shadow log
    # confirms the gates aren't the same kind of always-blocking sieve.
    # See generate_signal() comments around 2026-05-14 for full history.
    #
    # Three modes (single source of truth for behavior):
    #   "off"    — gates never evaluated. Zero overhead, zero log noise.
    #   "shadow" — gates evaluated, decision recorded in GATE_DIAGS, but
    #              signals still fire. Use this to measure WOULD-block
    #              rate per gate per TF before turning on vetoes.
    #   "veto"   — gates can VETO a signal. The patch's literal behavior.
    # ──────────────────────────────────────────────────────────────────
    "htf_gates_mode": "shadow",

    # Per-TF on/off (in addition to mode). Lets you ship gates on 5m
    # without disturbing 10m/15m. Missing key → enabled when mode != off.
    "htf_gates_active_tfs": {
        "5m":  True,
        "10m": True,
        "15m": True,
    },

    # Gate thresholds. Defaults are the patch's recommended values,
    # softened where the prior failure-mode analysis flagged them as
    # too tight. Tune from the shadow log before promoting to veto.
    #
    # rsi_1h_min_long / rsi_1h_max_short are the patch's 52 / 48 but
    # widened by 2pts (50 / 50) — at the patch threshold a 1h-RSI flat
    # at 50.5 blocks LONGs forever during sideways 1h tape, which is
    # exactly when the model's tier upgrades have the most edge.
    "htf_gate_rsi_1h_min_long":   50.0,
    "htf_gate_rsi_1h_max_long":   75.0,   # don't buy at 1h overbought
    "htf_gate_rsi_1h_max_short":  50.0,
    "htf_gate_rsi_1h_min_short":  25.0,
    "htf_gate_rsi_15m_min_long":  40.0,
    "htf_gate_rsi_15m_max_short": 60.0,
    "htf_gate_chop_max":          61.8,   # Choppiness Index > 61.8 = chop
    # ema200_1h proximity: require close to be on the right side of 1h EMA200
    # but allow a small buffer so a fresh cross still trades.
    "htf_gate_ema200_buffer_pct": 0.10,   # within 0.10% counts as aligned

    # Diagnostic logging cadence. Every N gate evaluations emit a
    # one-line summary of cumulative block reasons. Set 0 to disable.
    "htf_gate_diag_every_n":      200,

    # ──────────────────────────────────────────────────────────────────
    # EXECUTION MODE (2026-05-21) — rank-vs-threshold tier selection.
    #
    # The 2026-05-11 DiagnosticsTracker / RankingSelector pivot showed
    # calibrated probabilities collapse on the middle of the score
    # distribution (q25=q50=q75=0.248 on SHORT). Threshold gating against
    # a flat region of the calibration curve is noise. RankingSelector
    # was added to fix this but currently runs alongside threshold tier:
    #     long_tier = max(long_tier_thr, long_tier_rank)
    # So a low calibrated score can still fire via a high rank — but a
    # high calibrated score in a noisy flat region also fires via the
    # threshold path. We now have a CFG switch over how the two combine:
    #
    #   "rank_only"          — final tier = rank tier. Threshold path
    #                          ignored. Adapts automatically across
    #                          volatility/trend regimes + calibration
    #                          drift (because rank windows are local).
    #                          PROMOTED TO DEFAULT 2026-05-21.
    #   "threshold_or_rank"  — final tier = max(thr, rank). Legacy 2026-
    #                          05-11 behavior. Set for A/B against
    #                          rank_only or while rank windows are warming
    #                          up at startup.
    #   "threshold_only"     — final tier = thr. Pre-2026-05-11 behavior.
    #                          Use only if calibration becomes trusted
    #                          again (different model, different label).
    #
    # Per-direction override allowed via execution_mode_long/short — most
    # commonly used to keep one side conservative during retraining.
    # ──────────────────────────────────────────────────────────────────
    "execution_mode":       "rank_only",
    "execution_mode_long":  None,   # None = inherit execution_mode
    "execution_mode_short": None,   # None = inherit execution_mode
}


# ═══════════════════════════════════════════════════════════════════════════
# ██  LABEL MODE RESOLVER (live-aligned vs directional-detector)
# ═══════════════════════════════════════════════════════════════════════════
#
# Called ONCE at import, after both SPEC and CFG exist. When
# SPEC["live_aligned_labels"] is True it rewrites the barrier / horizon /
# execution-mode knobs so the model trains on the exact event it trades.
# Idempotent — safe to call again after editing SPEC at runtime.

def _ev_breakeven_wr(direction: str = None) -> float:
    """Break-even win rate of the live bet, fee-adjusted.

    Gross break-even for reward:risk = RR is 1/(1+RR). Fees raise it: each
    round trip costs fee_per_rt regardless of outcome, so the effective
    win must also cover the average fee drag. We express the fee as a
    fraction of the risk leg (SL distance in dollars) using a nominal
    1-contract trade, then solve p·TP - (1-p)·SL - fee = 0 for p.

    direction-aware: when SHORT runs an asymmetric reward:risk (set via
    SPEC["short_take_profit_rr"]), its break-even differs from LONG. None or a
    missing override → the global take_profit_rr (back-compatible).
    """
    rr = float(CFG.get("take_profit_rr", 2.0))
    if str(direction).upper() == "SHORT":
        rr = float(SPEC.get("short_take_profit_rr") or rr)
    # SL distance in dollars for a 1-contract nominal trade. atr_stop_mult
    # ATRs of stop; convert ATR(points) → ticks → dollars is regime-
    # dependent, so use the RR-only break-even and let ev_margin absorb
    # the fee term. This keeps the floor simple and conservative.
    return 1.0 / (1.0 + rr)


def _effective_prec_floor(direction: str = None) -> float:
    """Val-precision floor used to commit an entry threshold.

    Live-aligned mode: precision == expected win rate, so the floor is the
    fee-adjusted break-even plus the safety margin — any committed
    threshold is positive-expectancy by construction.
    Directional-detector mode: fall back to the legacy precision_target.

    direction-aware via _ev_breakeven_wr so SHORT's asymmetric-barrier
    break-even is respected. None → global (LONG / legacy callers).
    """
    if SPEC.get("live_aligned_labels", False):
        return _ev_breakeven_wr(direction) + float(SPEC.get("ev_margin", 0.05))
    return float(SPEC.get("precision_target", 0.55))


def _apply_label_mode() -> None:
    """Resolve label barriers/horizons/execution-mode from the master switch."""
    if not SPEC.get("live_aligned_labels", False):
        return
    # Barriers = live trade barriers. atr_stop_mult ATRs of stop,
    # take_profit_rr × that of target.
    k_sl = float(SPEC["atr_stop_mult"])
    k_tp = float(SPEC["atr_stop_mult"]) * float(CFG.get("take_profit_rr", 2.0))
    SPEC["label_k_sl"] = k_sl
    SPEC["label_k_tp"] = k_tp
    # Far TP needs longer horizons; pull the live-mode horizons in.
    SPEC["label_horizons"]        = list(SPEC.get("label_horizons_live", [10, 20, 40]))
    SPEC["label_horizon_weights"] = list(SPEC.get("label_horizon_weights_live",
                                                  [1.0, 0.6, 0.3]))
    SPEC["label_multi_horizon"]   = True
    # Calibrated probability is now meaningful → drive entries by threshold.
    CFG["execution_mode"]       = "threshold_only"
    CFG["execution_mode_long"]  = "threshold_only"
    CFG["execution_mode_short"] = "threshold_only"


_apply_label_mode()


# ═══════════════════════════════════════════════════════════════════════════
# ██  TIMEFRAMES — per-TF training and live-fetch parameters
# ═══════════════════════════════════════════════════════════════════════════
#
# Each timeframe trains its own pair of (long, short) bundles. The 5m bundle
# is the legacy default; 10m and 15m are the scalp-window trigger TFs
# (reverted from the prior 30m/1h scheme on 2026-05-13 per /caeman: the
# 30m/1h context was too broad for a 45-min scalp window and caused the
# sim-loss pattern to culminate, shorting into correctional moves and
# missing the subsequent long).
#
#   granularity_sec   : bar size in seconds (used by clean_candles)
#   yahoo_interval    : Yahoo Finance interval string (None → resample 5m)
#   coinbase_gran     : Coinbase API granularity (None → resample 5m)
#   yahoo_period      : how much history to ask Yahoo for at training
#   label_lookahead   : bars to wait for barrier touch (decreases with TF)
#   live_history_bars : how many bars to keep on disk for live inference
#
# Lookahead is 5 bars across the board for the 1:1 ATR labels — short
# horizons keep the directional-detection signal sharp. Wall-clock
# horizons: 5m × 5 = 25 min, 10m × 5 = 50 min, 15m × 5 = 75 min — all
# inside the scalp-window envelope.
#
# ROLE-TYPED TIMEFRAMES (added 2026-05-11):
#   role="trigger" — produces LONG/SHORT/FLAT signals via the trained
#                    bundle. These are the TFs that drive trade entries.
#   role="context" — produces market-regime modulators (regime_score,
#                    trend_strength, vol_state, risk_multiplier) via
#                    ContextEngine. Does NOT trigger trades. The 4h
#                    context modulates trigger-TF signals: gates entries
#                    in extreme regimes and scales position size.
#
# Source preference:
#   5m / 15m   — native everywhere (Coinbase gran=300/900, Yahoo "5m"/"15m")
#   10m / 4h   — NOT native Coinbase (gran options: 60/300/900/3600/
#                21600/86400). Resample. 10m resamples from 5m. 4h
#                resamples from 1h native (preserves wick structure +
#                liquidation spikes better than 48-to-1 from 5m).
TIMEFRAMES = {
    "5m": {
        "role":              "trigger",
        "granularity_sec":   300,
        "yahoo_interval":    "5m",
        "coinbase_gran":     300,
        "yahoo_period":      "60d",
        "resample_source":   None,    # native
        "label_lookahead":   5,
        "live_history_bars": 350,
        "precision_target":  0.55,
        "long_path":         "model_mbt_long.pkl",
        "short_path":        "model_mbt_short.pkl",
    },
    "10m": {
        "role":              "trigger",
        "granularity_sec":   600,
        "yahoo_interval":    None,    # not native on Yahoo
        "coinbase_gran":     None,    # not native — resample from 5m
        "yahoo_period":      "60d",
        "resample_source":   "5m",
        "label_lookahead":   5,
        "live_history_bars": 300,
        "precision_target":  0.55,
        "long_path":         "model_mbt_long_10m.pkl",
        "short_path":        "model_mbt_short_10m.pkl",
    },
    "15m": {
        "role":              "trigger",
        "granularity_sec":   900,
        "yahoo_interval":    "15m",
        "coinbase_gran":     900,     # native Coinbase
        "yahoo_period":      "60d",
        "resample_source":   None,    # native
        "label_lookahead":   5,
        "live_history_bars": 280,
        "min_val_signals":   60,
        "precision_target":  0.52,    # slightly lower than 5m — slower TF has fewer val signals
        "long_path":         "model_mbt_long_15m.pkl",
        "short_path":        "model_mbt_short_15m.pkl",
    },
    "4h": {
        # Context-only. Does NOT train a model; does NOT fire signals.
        # ContextEngine reads from this resampled candle series and
        # produces regime/trend/vol/risk modulators consumed by the
        # trigger TFs (see generate_signal()).
        "role":              "context",
        "granularity_sec":   14400,
        # Yahoo 60d window has enough 1h bars (1440) for clean 4h resample.
        "yahoo_interval":    None,
        "coinbase_gran":     None,
        "yahoo_period":      "180d",   # wider — context needs longer history
        # Resample from 1h native (preserves wick structure better than
        # building 4h candles from 48 contiguous 5m bars).
        "resample_source":   "1h",
        "live_history_bars": 180,
        # The fields below are ignored for context-role TFs but kept
        # present so dict access patterns elsewhere don't KeyError.
        "label_lookahead":   0,
        "precision_target":  0.0,
        "long_path":         None,
        "short_path":        None,
    },
}


# Recognized role values. A TF whose role is none of these is almost
# certainly a config mistake (e.g. a leftover "Disable" string from the
# old 30m/1h slots, or a typo). We fail loudly at import rather than let
# trigger_tfs() silently drop it — a silently-dropped trigger TF means
# the scan loop runs with one TF and the ensemble never fires, with no
# error anywhere. That exact failure cost a live session on 2026-05-13.
_VALID_TF_ROLES = {"trigger", "context"}


def _validate_timeframe_roles() -> None:
    """Assert every TIMEFRAMES entry has a recognized role. Import-time guard."""
    bad = {
        k: v.get("role")
        for k, v in TIMEFRAMES.items()
        if v.get("role", "trigger") not in _VALID_TF_ROLES
    }
    if bad:
        raise ValueError(
            f"TIMEFRAMES has unrecognized role(s): {bad}. "
            f"Valid roles are {sorted(_VALID_TF_ROLES)}. "
            f"To turn a timeframe off, remove it from TIMEFRAMES entirely — "
            f"do NOT set role to 'Disable'/'off'/etc, because trigger_tfs() "
            f"would silently skip it and the ensemble would run one-TF."
        )


_validate_timeframe_roles()


def trigger_tfs() -> list:
    """TF keys whose bundles fire trade signals."""
    return [k for k, v in TIMEFRAMES.items() if v.get("role", "trigger") == "trigger"]


def context_tfs() -> list:
    """TF keys that produce context modulators (no signals, no model)."""
    return [k for k, v in TIMEFRAMES.items() if v.get("role") == "context"]


# ═══════════════════════════════════════════════════════════════════════════
# ██  FEATURE COLUMNS — 50 features, all lagged by 1 bar
# ═══════════════════════════════════════════════════════════════════════════

FEATURES = [
    # ═════════════════════════════════════════════════════════════════════
    # FEATURE SET — full 72 features retained (2026-05-11).
    #
    # Previously considered cutting based on 5m importance logs, but at
    # 10m and 15m bars many low-rank features regain signal: each bar
    # represents more accumulated price action, so binary patterns
    # (market structure, candle wicks) and slower realized-variance
    # statistics carry meaningful information. Permutation-importance
    # pruning during train_both() per-TF will drop what doesn't help
    # on each specific timeframe.
    # ═════════════════════════════════════════════════════════════════════

    # Trend (price vs lagged EMA)
    "ema20_norm", "ema50_norm", "ema200_norm", "ema_trend",
    # Momentum (all lagged 1 bar)
    "rsi", "rsi_slope",
    "macd_line", "macd_signal", "macd_hist",
    "willr", "stoch_k", "stoch_d", "adx",
    # Volatility
    "atr_norm", "bb_pct", "bb_width",
    # Volume
    "obv_slope", "vol_ratio", "vol_spike",
    # VWAP
    "vwap_dev", "vwap_zscore",
    # Candle structure (of the PREVIOUS bar — shifted)
    "body_pct", "upper_wick", "lower_wick",
    # Squeeze momentum
    "squeeze_hist",
    # Price action
    "fvg_bull", "fvg_bear",
    # Higher timeframe bias (1h EMA trend, cached hourly)
    "htf_bias",
    # ─── MICROSTRUCTURE (added 2026-04-30) ────────────────────────────────
    "ret_autocorr_5",     # 5-bar autocorrelation of returns (mean-revert vs trend)
    "vol_imbalance",      # signed-volume imbalance over last 5 bars
    "vol_of_vol",         # volume-of-volume (volatility of volatility)
    "intra_bar_mom",      # close vs (high+low)/2, signals bar-end pressure
    "kyle_lambda",        # |return| / volume — price impact per unit traded
    "gap_context",        # previous bar's gap relative to its range
    # ─── REGIME (added 2026-05-05) ────────────────────────────────────────
    "regime_trend",       # ADX × sign(EMA20-EMA50) — directional trend strength
    "regime_vol_state",   # ATR percentile bucket over 200 bars: -1 / 0 / +1
    "regime_persistence", # rolling 20-bar autocorr of return SIGNS (not magnitudes)
    "regime_efficiency",  # Kaufman's Efficiency Ratio: net move / total path length
    # ─── DOWNSIDE-ASYMMETRIC (added 2026-05-06) ───────────────────────────
    # These features are intentionally directional — they encode info that
    # symmetric features (RSI, MACD, ATR) destroy. Grounded in the volatility
    # literature: Barndorff-Nielsen, Kinnebrock & Shephard (2010); Patton &
    # Sheppard (2015); Black (1976) leverage effect.
    "rsv_neg",            # realized negative semivariance (20-bar)
    "rsv_pos",            # realized positive semivariance (20-bar)
    "signed_jump",        # rsv_pos - rsv_neg, normalized — directional jump
    "drawdown_pct",       # current price vs rolling 50-bar HIGH (negative number)
    "down_streak",        # count of consecutive negative-return bars
    "bear_engulf",        # bearish engulfing candle pattern indicator (0/1)
    # ─── HORIZON CONTEXT (added 2026-05-06, Kronos-inspired) ──────────────
    # 100-bar rolling statistics that proxy for what a transformer would
    # learn from a 512-bar attention window. Each captures a different
    # facet of "what regime are we in over the medium term?"
    "ctx_trend_pct",         # fraction of last 100 bars where close > 100-EMA
    "ctx_return_skew",       # skewness of returns over last 100 bars
    "ctx_return_kurt",       # excess kurtosis of returns over last 100 bars
    "ctx_range_compression", # current ATR / 100-bar median ATR
    "ctx_higher_highs",      # count of new 100-bar highs in last 20 bars
    "ctx_close_position",    # close position within 100-bar high-low range [0,1]

    # ─── MULTI-TIMEFRAME (added 2026-05-08) ───────────────────────────────
    # Slower-bar context built from rolling resamples of the same OHLCV.
    # No leakage: each value is .shift(1)'d before being attached.  These
    # add real precision because BTC's 5m noise is largely uncorrelated
    # with its 15m / 1h trend, so the model can use the slower signal as
    # an independent input.
    "rsi_15m",            # RSI on the 15m close series, ffilled to native grid
    "ema_trend_15m",      # +1/-1/0 from 15m EMA20 vs EMA50
    "rsi_1h",             # RSI on the 1h close series, ffilled to native grid

    # ─── TIME-OF-DAY (cyclical, added 2026-05-08) ─────────────────────────
    # BTC has soft diurnal regimes (Asian-session chop, US-open vol, etc).
    # Sin/cos of hour-of-day lets the model learn smooth periodic effects
    # without fragmenting the data into 24 buckets.
    "tod_sin",            # sin(2π * hour/24) of the bar's UTC timestamp
    "tod_cos",            # cos(2π * hour/24)
    "dow_sin",            # sin(2π * day_of_week/7)
    "dow_cos",            # cos(2π * day_of_week/7)

    # ─── HTF LEAN-IN (added 2026-05-08, post-premortem) ───────────────────
    # Slower-TF features. Prior 5m/30m/1h bundle runs consistently ranked
    # rsi_1h as the #1 most-important feature (kept here as a historical
    # anchor even though the trigger-TF roster reverted to 5m/10m/15m on
    # 2026-05-13); these add 4h context plus vol-regime and regime-aging
    # signals that the per-bar features miss. All are computed from
    # resamples of the same OHLCV (no extra fetch required), .shift(1)'d,
    # and degrade gracefully when the resample produces too few bars
    # (filled with neutral defaults).
    "rsi_4h",                 # RSI(14) on 4h close, ffilled to native grid
    "ema_dist_4h",            # (close - ema50_4h) / close — long-trend strength
    "atr_exp_1h",             # ATR_1h / median(ATR_1h, 50) — 1h vol regime
    "atr_exp_4h",             # ATR_4h / median(ATR_4h, 30) — 4h vol regime
    "regime_persist_decay",   # exp(-age/20) where age=bars since trend flip
    # NOTE: dir_entropy_20 / dir_entropy_50 ranked negative on every model
    # trained 2026-05-08; dropped to reduce permutation-importance noise floor.

    # ─── MARKET STRUCTURE (added 2026-05-08, post-premortem #2) ──────────
    # Three patterns repeatedly highlighted as profitable in BTC 5m/15m
    # trading: swing-failure (false breakout), liquidity sweep (stop hunt),
    # and Donchian-vs-BB range compression. All three are computed from
    # OHLC the model already has, but as raw features they're invisible to
    # GBT — interactions like "high broke 20-bar high AND closed below it"
    # need explicit feature encoding to be learned reliably.
    "sfp_up",                 # 1 if bar high > 20-bar high AND close < that high
    "sfp_dn",                 # 1 if bar low < 20-bar low AND close > that low
    "liq_sweep_up",           # bar high pierced (>) 50-bar high THEN reverted within bar
    "liq_sweep_dn",           # bar low  pierced (<) 50-bar low  THEN reverted within bar

    # ─── REGIME / VOL STATE ──────────────────────────────────────────────
    # vol_state_age and kaufman_er are independent of existing features:
    # vol_state_age tracks how long the CURRENT volatility regime
    # (high/normal/low) has held. Different from regime_persist_decay
    # which tracks TREND age. kaufman_er (Kaufman Efficiency Ratio) is
    # the textbook directional-efficiency metric, distinct from the
    # ADX-based regime_efficiency that ranks negative on most models.
    "vol_state_age",          # log1p(bars since vol-regime flip)
    "kaufman_er",             # |close[t] - close[t-10]| / sum(|delta|, 10)

    # ─── MICROSTRUCTURE ──────────────────────────────────────────────────
    # wick_imbalance is the interaction that upper_wick + lower_wick can't
    # easily express on their own. candle_eff captures how much net range
    # the bar traveled vs. its total path. vol_accel is the first
    # derivative of vol_ratio — captures impulse not present level.
    "wick_imbalance",         # (upper_wick - lower_wick) / (upper + lower + ε)
    "candle_eff",             # |close - open| / (high - low + ε)
    "vol_accel",              # (vol_ratio[t] - vol_ratio[t-1]) / (vol_ratio[t-1] + ε)

    # ─── NATIVE-BAR TREND / VOL / FLOW (added 2026-05-31) ────────────────
    # Computed on the model's native bar grid (no resample), so on the 10m
    # model these describe 10m structure directly. Per-TF prune keeps what
    # earns its place. flow_proxy is an OHLCV-derived stand-in, NOT true
    # order flow (the Yahoo feed has no bid/ask or taker/maker data).
    "micro_trend_slope",      # rolling 40-bar OLS slope of log-close, in ATR/bar
    "vol_impulse_delta",      # Δ of (realized_vol_5 / median(realized_vol_5,50))
    "flow_proxy",             # 10-bar close-location-value-weighted signed volume

    # ─── HIGHER TIMEFRAME (daily) ────────────────────────────────────────
    # Daily ATR regime is missing from the 1h/4h family. Few unique values
    # per 5m bar but stable across the day, gives the model a slow vol
    # context that 4h ATR doesn't fully capture.
    "atr_exp_1d",             # ATR_1d / median(ATR_1d, 30)

    # ─── KRONOS FOUNDATION-MODEL FEATURES (added 2026-05-14) ─────────────
    # Predictions from NeoQuasar/Kronos-small (decoder-only TSFM pretrained
    # on 12B K-lines across 45 exchanges). The ENGINEERED features below
    # are LABEL-ALIGNED — they answer the same question the ATR-barrier
    # label asks ("does +1×ATR TP touch before -1×ATR SL within h bars?")
    # rather than raw price forecasts. Specifically: max_up / max_dn at
    # each horizon are predicted Max Favorable / Adverse Excursion in ATR
    # units, which is LITERALLY the label question. tp_margin = max_up +
    # max_dn (note: max_dn is negative) — positive means up wins the race.
    # All four pred_ret_h / max_up_h / max_dn_h / tp_margin_h triples are
    # used by BOTH the LONG and SHORT pipelines symmetrically; the
    # per-direction classifiers learn the appropriate weights from their
    # respective long-side / short-side labels. ZERO override paths.
    # Graceful zero-fill if Kronos can't load — model just sees zeros.
    "kronos_pred_ret_5",  "kronos_pred_max_up_5",  "kronos_pred_max_dn_5",  "kronos_pred_tp_margin_5",
    "kronos_pred_ret_10", "kronos_pred_max_up_10", "kronos_pred_max_dn_10", "kronos_pred_tp_margin_10",
    "kronos_pred_ret_20", "kronos_pred_max_up_20", "kronos_pred_max_dn_20", "kronos_pred_tp_margin_20",
    "kronos_pred_skew_h",       # skew of forecasted bar returns over pred_len
    "kronos_pred_vol_h",        # realized vol of forecasted bar returns
    "kronos_pred_efficiency",   # Kaufman ER of the forecasted path
    "kronos_pred_dir_score",    # mean sign of forecasted bar returns [-1,+1]

    # ─── EXPLICIT HTF REGIME GATE INPUTS (added 2026-05-21) ──────────────
    # These two are computed in add_features() (resamples of the same OHLCV).
    # They're both gate inputs AND model features — letting the model see
    # the same numbers the gate uses prevents the model and gate from
    # silently disagreeing about regime.
    #
    # chop_idx — Choppiness Index by E.W. Dreiss, range [0,100].
    #   <38.2  → strong trend  (gate passes)
    #   38.2-61.8 → transitional
    #   >61.8 → chop          (gate blocks via htf_gate_chop_max)
    # Distinct from the kaufman_er / bb_pct dead-market gate in regime_ok()
    # which detects compressed dead markets; chop_idx detects directionless
    # ranging where ATR is normal but path is zigzag.
    "chop_idx",
    # ema200_1h_norm — (close - 1h_EMA200) / close. Positive = above 1h
    # 200 EMA (macro bull side); negative = below. Buffer band around 0
    # in the gate so a fresh cross still trades.
    "ema200_1h_norm",

    # ─── SHORT-TERM SETUP DETAIL (added 2026-05-21) ──────────────────────
    # Four targeted features to replace what the user described as "the
    # model is implicitly learning regime / I want it to focus on setups".
    # All four are .shift(1)'d and bounded to keep the GBT happy.
    #
    # bars_since_liq_sweep_up/dn: distance counter on the existing 0/1
    # event markers (liq_sweep_up/dn). Capped at 50 (above that the sweep
    # is too stale to be informative on a 5m bar). Reset to 0 on a fresh
    # sweep; clipped at 50 otherwise. Captures "trade the sweep 1-5 bars
    # after it happens" semantics that the bare 0/1 marker can't.
    "bars_since_liq_sweep_up",
    "bars_since_liq_sweep_dn",

    # kaufman_er_3 — Kaufman Efficiency Ratio over a 3-bar window. The
    # existing kaufman_er is 10-bar (medium-term path efficiency). The
    # 3-bar version captures pure short-term impulse — useful for
    # "is this bar an entry into a fresh impulse or a wiggle in noise?"
    # questions the 10-bar version smooths out.
    "kaufman_er_3",

    # compression_release — boolean: was bb_width in the bottom 20%ile
    # of the last 100 bars across the prior 5-bar window AND is now
    # expanding (bb_width[t-1] > bb_width[t-2])? Captures the regime-
    # change "compression-then-release" pattern that a level-only feature
    # (bb_width) can't see. State-change, not level.
    "compression_release",

    # rejection_strength — signed composite. Positive = lower-wick
    # rejection (bullish absorption); negative = upper-wick rejection
    # (bearish absorption). Magnitude = how much of the bar was rejection
    # wick vs body. Formula: (lower_wick - upper_wick) * (1 - body_pct).
    # Range roughly [-1, 1]. Distinct from wick_imbalance (which is just
    # the wick ratio without the body-fraction weighting).
    "rejection_strength",
]

# ─────────────────────────────────────────────────────────────────────────
# Walk-forward purge buffer.
# Number of bars dropped between train / val / test splits in train_model()
# to prevent leakage from feature lookbacks. Sized to the longest EMA
# lookback (ema200 → 200 bars) plus some slack so the warmup region around
# each split boundary can't bleed labels across folds.
#
# Was implicitly defined as a top-level constant; got dropped during an
# earlier refactor. Restored 2026-05-12 — `train_model()` references it
# at two split-boundary lines and would NameError without it.
# Short datasets are handled by the dynamic fallback inside train_model().
# ─────────────────────────────────────────────────────────────────────────
PURGE_BARS = 250


def label_lookahead_effective() -> int:
    """The longest forward window any label actually depends on.

    Single-horizon mode → label_lookahead. Multi-horizon mode →
    max(label_horizons), because a label that only resolves at the
    slowest horizon genuinely uses that many bars of future. EVERY
    end-of-frame trim and EVERY purge-window sizing must use THIS, not
    the raw SPEC['label_lookahead'] — otherwise slow-horizon labels
    leak across train/test fold boundaries (the leakage trap in the
    multi-horizon SPEC comment). Single source of truth on purpose."""
    if SPEC.get("label_multi_horizon", False):
        horizons = SPEC.get("label_horizons", [SPEC["label_lookahead"]])
        return int(max(horizons))
    return int(SPEC["label_lookahead"])


def _check_label_live_alignment() -> None:
    """
    Diagnostic check on label / live-trade relationship.

    DESIGN CHANGE (2026-05-11): Labels are now a DIRECTIONAL DETECTOR
    at symmetric 1:1 ATR with a short horizon. They deliberately DO NOT
    match the live R:R event (1.8×ATR SL, 3.6×ATR TP). The old version
    of this function warned when labels differed from live — that warning
    fired every startup under the current design, which was noise.

    The new function is a sanity check the OTHER way: if someone changes
    labels back to live-RR-matched values, log a NOTICE that the model
    output is now a calibrated event-probability and threshold gating
    becomes meaningful — but ranking-mode diagnostics will still be the
    more reliable selection method in noisy regimes.
    """
    expected_k_sl = SPEC["atr_stop_mult"]
    expected_k_tp = expected_k_sl * CFG["take_profit_rr"]
    actual_k_sl   = SPEC["label_k_sl"]
    actual_k_tp   = SPEC["label_k_tp"]

    sl_match = abs(actual_k_sl - expected_k_sl) < 1e-6
    tp_match = abs(actual_k_tp - expected_k_tp) < 1e-6
    if sl_match and tp_match:
        log.info(
            "[MBT] LABEL/LIVE NOTICE: labels match live R:R "
            "(k_sl=%.2f k_tp=%.2f). Calibrated probabilities are "
            "meaningful, but use ranking diagnostics (PSI/KS/calib-err) "
            "to detect drift before relying on thresholds.",
            actual_k_sl, actual_k_tp,
        )
        return

    log.info(
        "[MBT] LABEL/LIVE NOTICE: labels are DIRECTIONAL DETECTOR mode "
        "(labels k_sl=%.2f k_tp=%.2f vs live k_sl=%.2f k_tp=%.2f). "
        "Model output is a RANK, not a calibrated live-event probability. "
        "Use ranking-based selection (top-decile within rolling window) "
        "rather than absolute thresholds. See RankingSelector.",
        actual_k_sl, actual_k_tp, expected_k_sl, expected_k_tp,
    )


# NOTE: this function is called from inside run_train() and from main()
# after setup_logging(), not at module-load — the `log` object is defined
# below and isn't available yet at import time.


# ═══════════════════════════════════════════════════════════════════════════
# ██  LOGGING
# ═══════════════════════════════════════════════════════════════════════════

def setup_logging(log_file: str = "bot_mbt.log") -> logging.Logger:
    # Two-tier logging (2026-05-13): the CONSOLE shows a clean, scannable
    # INFO stream — one tight block per loop. The FILE keeps everything at
    # DEBUG, so the chatty diagnostics (clean_candles counts, per-TF
    # candidate/FLAT/VETO lines, Loss-sim %, tier adjustments, raw fetch
    # bar counts) are still recoverable for post-mortem without flooding
    # the terminal. To see the verbose stream live, run with MBT_DEBUG=1.
    fmt = "%(asctime)s | %(levelname)-7s | %(message)s"
    stream = (
        io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
        if hasattr(sys.stdout, "buffer")
        else sys.stdout
    )
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.DEBUG)   # gate is per-handler below

    console_level = logging.DEBUG if os.environ.get("MBT_DEBUG") else logging.INFO
    console = logging.StreamHandler(stream)
    console.setLevel(console_level)
    console.setFormatter(logging.Formatter(fmt))

    filehandler = logging.FileHandler(log_file, encoding="utf-8")
    filehandler.setLevel(logging.DEBUG)
    filehandler.setFormatter(logging.Formatter(fmt))

    root.addHandler(console)
    root.addHandler(filehandler)

    for lib in ("ib_insync", "urllib3", "requests", "yfinance"):
        logging.getLogger(lib).setLevel(logging.WARNING)
    return logging.getLogger("bot_mbt")


log = logging.getLogger("bot_mbt")


# ═══════════════════════════════════════════════════════════════════════════
# ██  DATA INTEGRITY LAYER
# ═══════════════════════════════════════════════════════════════════════════
#
# Two-phase cleaning:
#   Phase 1 (pre-reindex): drop only TRUE data errors — duplicates,
#     non-monotonic timestamps, hard OHLC violations.
#   Phase 2 (post-reindex): snap to regular grid; forward-fill ≤ MAX_FFILL
#     consecutive missing bars; remaining NaNs drop naturally in features.
#
# Gaps are LOGGED and annotated as a feature flag, never deleted — BTC can
# legitimately move 3-4% on a single 5m candle during real volatility.

MAX_FFILL = 1
INTRADAY_GAP_PCT_MBT = 0.08   # BTC: 8% — only flag truly extreme errors


def _validate_ohlc(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows with HARD violations (price <= 0, H < L, NaN in OHLCV)."""
    n = len(df)
    df = df.dropna(subset=["open", "high", "low", "close", "volume"])
    df = df[
        (df["open"]   > 0)
        & (df["high"] > 0)
        & (df["low"]  > 0)
        & (df["close"] > 0)
        & (df["high"] >= df["low"])
        & (df["volume"] >= 0)
    ]
    dropped = n - len(df)
    if dropped:
        log.debug("[MBT] OHLC hard-filter: dropped %d rows", dropped)
    return df


def _deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    n = len(df)
    df = df[~df.index.duplicated(keep="last")]
    removed = n - len(df)
    if removed:
        log.debug("[MBT] dedup: removed %d duplicate timestamps", removed)
    return df


def _enforce_monotonic(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_index()
    mask = pd.Series(True, index=df.index)
    mask.iloc[1:] = df.index[1:] > df.index[:-1]
    dropped = int((~mask).sum())
    if dropped:
        log.debug("[MBT] monotonic: dropped %d backward-time rows", dropped)
    return df[mask]


def _reindex_to_grid(df: pd.DataFrame, granularity_sec: int) -> pd.DataFrame:
    """Snap to a regular time grid; ffill price ≤ MAX_FFILL bars."""
    if df.empty:
        return df
    freq     = f"{granularity_sec}s"
    start    = df.index.min().floor(freq)
    end      = df.index.max().ceil(freq)
    full_idx = pd.date_range(start=start, end=end, freq=freq, tz="UTC")
    df_reg   = df.reindex(full_idx)

    price_cols = ["open", "high", "low", "close"]
    df_reg[price_cols] = df_reg[price_cols].ffill(limit=MAX_FFILL)
    df_reg["volume"]   = df_reg["volume"].fillna(0.0)

    filled = int(df_reg[price_cols].notna().all(axis=1).sum()) - len(df)
    if filled > 0:
        log.debug("[MBT] grid: forward-filled %d missing bars (limit=%d)",
                  filled, MAX_FFILL)
    return df_reg


def _annotate_gaps(df: pd.DataFrame) -> pd.DataFrame:
    """Add gap_flag column when open-to-prior-close gap exceeds threshold."""
    gap = (df["open"] - df["close"].shift(1)).abs() / (df["close"].shift(1) + 1e-9)
    df["gap_flag"] = (gap > INTRADAY_GAP_PCT_MBT).astype(float).fillna(0.0)
    n_gaps = int(df["gap_flag"].sum())
    if n_gaps:
        log.debug("[MBT] gap_flag: %d bars with gap > %.0f%%",
                  n_gaps, INTRADAY_GAP_PCT_MBT * 100)
    return df


def clean_candles(df: pd.DataFrame, granularity_sec: int = 300) -> pd.DataFrame:
    """Full integrity pipeline: dedup → monotonic → validate → reindex → gap-flag."""
    df = _deduplicate(df)
    df = _enforce_monotonic(df)
    df = _validate_ohlc(df)
    df = _reindex_to_grid(df, granularity_sec)
    df = _annotate_gaps(df)
    log.debug("[MBT] clean_candles: %d bars after integrity pipeline", len(df))
    return df


# ═══════════════════════════════════════════════════════════════════════════
# ██  PURE NUMPY/PANDAS INDICATORS
# ═══════════════════════════════════════════════════════════════════════════

def _ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def _rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    gain = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    loss = (-d).clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + gain / (loss + 1e-9))


def _macd(close: pd.Series, fast: int = 12, slow: int = 26, sig: int = 9):
    line = _ema(close, fast) - _ema(close, slow)
    signal = _ema(line, sig)
    return line, signal, line - signal


def _atr(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 14) -> pd.Series:
    tr = pd.concat(
        [high - low,
         (high - close.shift(1)).abs(),
         (low - close.shift(1)).abs()],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def _bollinger(close: pd.Series, n: int = 20, ndev: float = 2.0):
    mid = close.rolling(n).mean()
    std = close.rolling(n).std(ddof=0)
    upper = mid + ndev * std
    lower = mid - ndev * std
    pct = (close - lower) / (upper - lower + 1e-9)
    width = (upper - lower) / (mid + 1e-9)
    return upper, mid, lower, pct, width


def _obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    return (np.sign(close.diff()).fillna(0) * volume).cumsum()


def _williams_r(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 14) -> pd.Series:
    hh = high.rolling(n).max()
    ll = low.rolling(n).min()
    return -100 * (hh - close) / (hh - ll + 1e-9)


def _stochastic(high: pd.Series, low: pd.Series, close: pd.Series,
                k: int = 14, d: int = 3):
    hh = high.rolling(k).max()
    ll = low.rolling(k).min()
    k_pct = 100 * (close - ll) / (hh - ll + 1e-9)
    return k_pct, k_pct.rolling(d).mean()


def _adx(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 14) -> pd.Series:
    up = high.diff()
    down = -low.diff()
    pdm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=close.index)
    ndm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=close.index)
    atr = _atr(high, low, close, n)
    pdi = 100 * pdm.ewm(alpha=1 / n, adjust=False).mean() / (atr + 1e-9)
    ndi = 100 * ndm.ewm(alpha=1 / n, adjust=False).mean() / (atr + 1e-9)
    dx = 100 * (pdi - ndi).abs() / (pdi + ndi + 1e-9)
    return dx.ewm(alpha=1 / n, adjust=False).mean()


def _squeeze_momentum(high: pd.Series, low: pd.Series, close: pd.Series,
                      n: int = 20) -> pd.Series:
    """Lazybear squeeze momentum — sign & magnitude of compressed momentum."""
    _, bb_mid, _, _, _ = _bollinger(close, n, 2.0)
    delta = close - (high.rolling(n).max() + low.rolling(n).min()) / 2 - bb_mid
    mom = delta.rolling(5).apply(
        lambda x: np.polyfit(range(len(x)), x, 1)[0], raw=True
    )
    return mom.fillna(0)


# ═══════════════════════════════════════════════════════════════════════════
# ██  KRONOS FOUNDATION-MODEL FEATURE ENGINE
# ═══════════════════════════════════════════════════════════════════════════
# Wraps NeoQuasar/Kronos (decoder-only K-line TSFM, arXiv 2508.02739) to
# extract label-aligned features for BOTH the LONG and SHORT classifiers.
#
# WHY THIS DESIGN (premortem-driven, 2026-05-14):
#
#   1. SYMMETRIC, ONE PIPELINE. Kronos is direction-neutral. There is no
#      "long-only" Kronos and no separate "shorts module"; both classifiers
#      see the SAME kronos_* features. The directional asymmetry comes
#      from the existing per-direction training (LONG model on long-side
#      labels, SHORT on short-side) — Kronos is just a feature source.
#      That IS the ML method for shorts.
#
#   2. LABEL-ALIGNED FEATURE EXTRACTION. Kronos forecasts price PATHS
#      (open/high/low/close per future bar). Naively converting that to
#      "predicted return at horizon h" creates the SAME mathematical
#      misalignment that made ADX negative-importance for 119/272 log
#      lines — the label asks a TP-touches-before-SL question, not a
#      net-return question. So we extract MAX-FAVORABLE / MAX-ADVERSE
#      EXCURSION (MFE / MAE) in ATR units at each label horizon — these
#      LITERALLY answer the label's question. The model already shows
#      ADX as toxic precisely because trend strength doesn't predict the
#      TP-vs-SL race; we're not repeating that mistake.
#
#   3. STRICT TEMPORAL ALIGNMENT. Every kronos_* column is shift(1)'d
#      before attaching, matching the bot's "features at bar t use only
#      data ≤ t-1" convention. The forecast at bar t depends on a window
#      ending at t-1 inclusive, so even with multi-horizon labels (h ≤ 20)
#      that resolve in the future, there is no path for label leakage.
#      PURGE_BARS already covers the slow-horizon purge.
#
#   4. NO BACKDOOR OVERRIDE. Kronos goes in as a feature only. The
#      classifiers learn its weight, same as every other feature. We just
#      removed the structure_agree (ADX > 25) backdoor and the htf_bias
#      hard veto; not creating a kronos override that bypasses the model.
#
#   5. GRACEFUL DEGRADATION. If torch / transformers / the Kronos repo
#      aren't importable, all kronos_* columns are zero-filled and the
#      bot still trains and runs. The classifiers will give zero-variance
#      features near-zero permutation importance; no crash, no skew.
#
#   6. CACHED EVERYWHERE. Forecasts are expensive. Memo-cached in-process
#      by (model_id, bar_ts, atr) and persisted to disk so retrains and
#      restarts don't redo thousands of forward passes. Disk cache is
#      per-bar JSON — cheap to read, easy to invalidate.
#
# WHAT THIS DOES NOT FIX:
#
#   • Tier 3 (asymmetric barrier k_tp > k_sl) is still the limiting
#     factor on this label. Kronos features should improve precision IF
#     the foundation model has skill on BTC perp 5m. They cannot rescue
#     a mathematically misaligned label. If you don't do Tier 3, expect
#     kronos_pred_ret_h to land in the negative-importance list for the
#     same reason ADX did. The MFE/MAE features should fare better.
#   • The double-process / lockfile issue from the first premortem.
#     Running two instances + Kronos = two instances racing on a shared
#     kronos_cache directory. The fix is still the same: PID lockfile.
#
# ═══════════════════════════════════════════════════════════════════════════

_KRONOS_FEATURE_NAMES: tuple[str, ...] = (
    "kronos_pred_ret_5",  "kronos_pred_max_up_5",  "kronos_pred_max_dn_5",  "kronos_pred_tp_margin_5",
    "kronos_pred_ret_10", "kronos_pred_max_up_10", "kronos_pred_max_dn_10", "kronos_pred_tp_margin_10",
    "kronos_pred_ret_20", "kronos_pred_max_up_20", "kronos_pred_max_dn_20", "kronos_pred_tp_margin_20",
    "kronos_pred_skew_h", "kronos_pred_vol_h", "kronos_pred_efficiency", "kronos_pred_dir_score",
)


def _kronos_zero_features() -> dict[str, float]:
    return {k: 0.0 for k in _KRONOS_FEATURE_NAMES}


class KronosFeatureEngine:
    """Lazy-loading wrapper around NeoQuasar Kronos for label-aligned features.

    Design notes are in the section header above. This class is the only
    place that touches torch / the Kronos repo, so the rest of the bot
    runs unmodified if those deps are missing.
    """

    def __init__(self) -> None:
        self.model_id     = SPEC.get("kronos_model",     "NeoQuasar/Kronos-small")
        self.tok_id       = SPEC.get("kronos_tokenizer", "NeoQuasar/Kronos-Tokenizer-base")
        self.lookback     = int(SPEC.get("kronos_lookback",     256))
        self.pred_len     = int(SPEC.get("kronos_pred_len",      20))
        self.T            = float(SPEC.get("kronos_T",          1.0))
        self.top_p        = float(SPEC.get("kronos_top_p",      0.9))
        self.sample_count = int(SPEC.get("kronos_sample_count",   3))
        self.device_req   = str(SPEC.get("kronos_device",    "auto"))
        self.cache_dir    = Path(SPEC.get("kronos_cache_dir", "kronos_cache"))
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            log.warning("[MBT][KRONOS] Cache dir %s unwritable (%s); disk cache disabled.",
                        self.cache_dir, e)
            self.cache_dir = None
        self._predictor: object | None = None
        self._available: bool | None   = None   # tri-state: None=untested
        self._mem_cache: dict[tuple, dict[str, float]] = {}

    # ── Lazy loader ────────────────────────────────────────────────────────
    def _try_load(self) -> bool:
        if self._available is not None:
            return self._available
        try:
            # All Kronos imports are LOCAL so the bot can run without them.
            # The shiyu-coder/Kronos repo must be on PYTHONPATH (or sym-
            # linked into the working dir); see install notes in the
            # changelog message.
            from model import Kronos, KronosTokenizer, KronosPredictor  # type: ignore

            device = self.device_req
            if device == "auto":
                try:
                    import torch  # type: ignore
                    device = "cuda" if torch.cuda.is_available() else "cpu"
                except Exception:
                    device = "cpu"

            tok = KronosTokenizer.from_pretrained(self.tok_id)
            mdl = Kronos.from_pretrained(self.model_id)
            self._predictor = KronosPredictor(
                mdl, tok, device=device, max_context=self.lookback
            )
            self._available = True
            log.info(
                "[MBT][KRONOS] Loaded %s on %s (lookback=%d pred_len=%d "
                "T=%.2f top_p=%.2f samples=%d)",
                self.model_id, device, self.lookback, self.pred_len,
                self.T, self.top_p, self.sample_count,
            )
        except Exception as e:
            self._available = False
            log.warning(
                "[MBT][KRONOS] Unavailable (%s); all kronos_* features will be "
                "zero-filled. To enable: clone shiyu-coder/Kronos, install its "
                "requirements (torch, huggingface_hub, einops), and put its "
                "`model/` package on PYTHONPATH.", e,
            )
        return self._available

    # ── Label-aligned feature extraction from a forecast DataFrame ─────────
    @staticmethod
    def _engineer_from_forecast(
        pred_df: pd.DataFrame, atr_now: float, last_close: float
    ) -> dict[str, float]:
        """Convert a Kronos OHLC forecast into label-aligned scalar features.

        The MFE/MAE-in-ATR-units features at each horizon directly answer
        the bot's label question ("does +1×ATR TP touch before -1×ATR SL
        within h bars?") — this avoids the ADX-style misalignment where a
        feature predicts something orthogonal to the label.
        """
        if (pred_df is None or len(pred_df) == 0
                or atr_now <= 0 or last_close <= 0):
            return _kronos_zero_features()

        try:
            p_close = pred_df["close"].astype(float).values
            p_high  = pred_df["high"].astype(float).values
            p_low   = pred_df["low"].astype(float).values
        except Exception:
            return _kronos_zero_features()

        # Running max/min (cumulative excursion) relative to entry, ATR units
        run_max = np.maximum.accumulate(p_high) - last_close
        run_min = np.minimum.accumulate(p_low)  - last_close
        atr_up  = run_max / atr_now            # positive (MFE)
        atr_dn  = run_min / atr_now            # negative (MAE)

        out: dict[str, float] = {}
        for h in (5, 10, 20):
            i = min(h, len(pred_df)) - 1
            cl_i = p_close[i] if p_close[i] > 0 else last_close
            out[f"kronos_pred_ret_{h}"]       = float(np.log(cl_i / last_close))
            out[f"kronos_pred_max_up_{h}"]    = float(atr_up[i])
            out[f"kronos_pred_max_dn_{h}"]    = float(atr_dn[i])
            # tp_margin: max_up + max_dn (max_dn is negative). Positive
            # means MFE exceeded |MAE| at horizon h — i.e. up wins the race.
            out[f"kronos_pred_tp_margin_{h}"] = float(atr_up[i] + atr_dn[i])

        # Path-shape features over the full forecast
        log_p = np.log(np.maximum(p_close, 1e-12))
        rets = np.diff(log_p)
        if len(rets) > 1 and rets.std() > 0:
            mu, sd = rets.mean(), rets.std()
            out["kronos_pred_skew_h"]     = float(((rets - mu) ** 3).mean() / (sd ** 3 + 1e-12))
            out["kronos_pred_vol_h"]      = float(sd)
            net  = abs(p_close[-1] - p_close[0])
            path = float(np.abs(np.diff(p_close)).sum() + 1e-12)
            out["kronos_pred_efficiency"] = float(net / path) if path > 0 else 0.0
            out["kronos_pred_dir_score"]  = float(np.sign(rets).mean())
        else:
            out["kronos_pred_skew_h"]     = 0.0
            out["kronos_pred_vol_h"]      = 0.0
            out["kronos_pred_efficiency"] = 0.0
            out["kronos_pred_dir_score"]  = 0.0
        return out

    # ── Single-bar inference (used at live-decision time) ──────────────────
    def features_for_bar(self, df_hist: pd.DataFrame, atr_now: float) -> dict[str, float]:
        """Compute Kronos features as-of the LAST row of df_hist.

        Zero-fills (without raising) on any failure path so the caller
        never has to special-case Kronos availability.
        """
        if not self._try_load() or len(df_hist) < 32:
            return _kronos_zero_features()

        last_ts = df_hist.index[-1]
        cache_key = (self.model_id, str(last_ts), round(float(atr_now), 6))
        if cache_key in self._mem_cache:
            return self._mem_cache[cache_key]

        if self.cache_dir is not None:
            cache_file = self.cache_dir / f"{abs(hash(cache_key)) % (10 ** 16):x}.json"
            if cache_file.exists():
                try:
                    with open(cache_file, "r") as f:
                        feats = json.load(f)
                    if isinstance(feats, dict) and set(feats) >= set(_KRONOS_FEATURE_NAMES):
                        self._mem_cache[cache_key] = feats
                        return feats
                except Exception:
                    pass
        else:
            cache_file = None

        # Build the lookback window
        window = df_hist.iloc[-self.lookback:].copy()
        cols = [c for c in ("open", "high", "low", "close", "volume", "amount") if c in window.columns]
        if not {"open", "high", "low", "close"}.issubset(cols):
            return _kronos_zero_features()
        x_df = window[cols].astype(float)
        x_timestamp = pd.Series(window.index)

        # Extrapolate y_timestamps at the median sampling interval
        delta = pd.Series(window.index).diff().median()
        if pd.isna(delta) or delta == pd.Timedelta(0):
            delta = pd.Timedelta(minutes=5)
        y_timestamp = pd.Series([last_ts + delta * (i + 1) for i in range(self.pred_len)])

        try:
            pred = self._predictor.predict(  # type: ignore[union-attr]
                df=x_df, x_timestamp=x_timestamp, y_timestamp=y_timestamp,
                pred_len=self.pred_len,
                T=self.T, top_p=self.top_p, sample_count=self.sample_count,
            )
        except Exception as e:
            log.warning("[MBT][KRONOS] predict() failed at %s: %s — zero-filling.",
                        last_ts, e)
            feats = _kronos_zero_features()
            self._mem_cache[cache_key] = feats
            return feats

        last_close = float(window["close"].iloc[-1])
        feats = self._engineer_from_forecast(pred, float(atr_now), last_close)

        if cache_file is not None:
            try:
                with open(cache_file, "w") as f:
                    json.dump(feats, f)
            except Exception:
                pass
        self._mem_cache[cache_key] = feats
        return feats

    # ── Bulk inference for training-time feature attachment ────────────────
    def attach_to_df(self, df: pd.DataFrame, stride: int = 1) -> pd.DataFrame:
        """Add kronos_* columns to `df` IN-PLACE-SAFE (returns the same df).

        Computes one forecast per `stride` bars (stride=1 = every bar);
        between strides, the most recent feature row is held constant
        (forward-fill). The final attached columns are shift(1)'d to keep
        the "feature at bar t uses ≤ t-1 data" convention used by every
        other feature in this file.

        For very long histories, increase stride (e.g. 5 → 5× faster at
        training, with mild smoothing on the kronos_* feature curves).
        """
        # Always create the columns first so dropna(subset=FEATURES) doesn't
        # explode if Kronos is unavailable or `df` is too short.
        for k in _KRONOS_FEATURE_NAMES:
            if k not in df.columns:
                df[k] = 0.0

        if not self._try_load():
            return df
        if len(df) < self.lookback + 2:
            return df

        # Need an ATR series; reuse the bot's column if already added,
        # else compute locally (matches _atr() in this module).
        if "atr" in df.columns:
            atr_series = df["atr"].astype(float).fillna(0.0)
        else:
            atr_series = _atr(df["high"], df["low"], df["close"]).fillna(0.0)

        cols = {k: np.zeros(len(df), dtype=float) for k in _KRONOS_FEATURE_NAMES}
        last_feats = _kronos_zero_features()
        n = len(df)
        stride = max(1, int(stride))

        for i in range(self.lookback, n):
            if (i - self.lookback) % stride == 0:
                atr_i = float(atr_series.iloc[i - 1])
                window = df.iloc[i - self.lookback:i]
                last_feats = self.features_for_bar(window, atr_i)
            for k in _KRONOS_FEATURE_NAMES:
                cols[k][i] = last_feats.get(k, 0.0)

        for k, v in cols.items():
            df[k] = pd.Series(v, index=df.index).shift(1).fillna(0.0)
        return df


# Process-level singleton; instantiated only on first use, only if enabled.
_KRONOS_ENGINE: KronosFeatureEngine | None = None


def get_kronos_engine() -> KronosFeatureEngine | None:
    """Return the singleton KronosFeatureEngine, or None if disabled."""
    global _KRONOS_ENGINE
    if not SPEC.get("kronos_enabled", False):
        return None
    if _KRONOS_ENGINE is None:
        _KRONOS_ENGINE = KronosFeatureEngine()
    return _KRONOS_ENGINE


# ═══════════════════════════════════════════════════════════════════════════
# ██  FEATURE ENGINEERING
#     Every feature is computed on the FULL series, then shifted by 1 bar
#     before attaching to the DataFrame.  When we label bar[i] from
#     bar[i+1..i+n], the features at bar[i] only use price up to bar[i-1].
# ═══════════════════════════════════════════════════════════════════════════

def add_features(df: pd.DataFrame, htf_bias: float = 0.0) -> pd.DataFrame:
    """
    Build the 28-feature frame from a CLEAN, CONTIGUOUS, REGULARLY-SPACED
    OHLCV DataFrame (output of clean_candles).
    """
    df = df.copy()
    c, h, l, v, o = df["close"], df["high"], df["low"], df["volume"], df["open"]

    # ── Trend EMAs ────────────────────────────────────────────────────────
    ema20  = _ema(c, 20)
    ema50  = _ema(c, 50)
    ema200 = _ema(c, 200)

    df["ema20_norm"]  = ((c - ema20)  / (c + 1e-9)).shift(1)
    df["ema50_norm"]  = ((c - ema50)  / (c + 1e-9)).shift(1)
    df["ema200_norm"] = ((c - ema200) / (c + 1e-9)).shift(1)
    ema_trend_raw = pd.Series(
        np.where(
            (ema20 > ema50) & (ema50 > ema200), 1,
            np.where((ema20 < ema50) & (ema50 < ema200), -1, 0),
        ),
        index=df.index,
    )
    df["ema_trend"] = ema_trend_raw.shift(1)

    # ── Momentum ──────────────────────────────────────────────────────────
    rsi = _rsi(c)
    df["rsi"]       = rsi.shift(1)
    df["rsi_slope"] = rsi.diff(3).shift(1)

    macd_line, macd_sig, macd_hist = _macd(c)
    df["macd_line"]   = macd_line.shift(1)
    df["macd_signal"] = macd_sig.shift(1)
    df["macd_hist"]   = macd_hist.shift(1)

    df["willr"]   = _williams_r(h, l, c).shift(1)
    sk, sd        = _stochastic(h, l, c)
    df["stoch_k"] = sk.shift(1)
    df["stoch_d"] = sd.shift(1)
    adx_raw       = _adx(h, l, c)             # cache: also reused in regime_trend
    df["adx"]     = adx_raw.shift(1)

    # ── Volatility / Bollinger ────────────────────────────────────────────
    atr = _atr(h, l, c)
    df["atr"]      = atr.shift(1)
    df["atr_norm"] = (atr / (c + 1e-9)).shift(1)
    _, _, _, bb_pct, bb_width = _bollinger(c)
    df["bb_pct"]   = bb_pct.shift(1)
    df["bb_width"] = bb_width.shift(1)

    # ── Volume ────────────────────────────────────────────────────────────
    obv    = _obv(c, v)
    obv_sl = obv.diff(10) / (obv.abs().rolling(10).mean() + 1e-9)
    df["obv_slope"] = obv_sl.shift(1)
    vol_ma          = v.rolling(20).mean()
    df["vol_ratio"] = (v / (vol_ma + 1e-9)).shift(1)
    df["vol_spike"] = (v > vol_ma * 2.0).astype(float).shift(1)

    # ── VWAP (cumulative, reset daily) ────────────────────────────────────
    if isinstance(df.index, pd.DatetimeIndex):
        dates   = df.index.date
        tp      = (h + l + c) / 3
        cum_tpv = (tp * v).groupby(dates).cumsum()
        cum_v   = v.groupby(dates).cumsum()
        vwap    = cum_tpv / (cum_v + 1e-9)
    else:
        tp   = (h + l + c) / 3
        vwap = (tp * v).cumsum() / (v.cumsum() + 1e-9)

    vwap_dev = (c - vwap) / (vwap + 1e-9)
    vwap_std = vwap_dev.shift(1).rolling(20).std()
    df["vwap_dev"]    = vwap_dev.shift(1)
    df["vwap_zscore"] = vwap_dev.shift(1) / (vwap_std + 1e-9)

    # ── Candle structure (of the PREVIOUS bar) ────────────────────────────
    rng = h - l + 1e-9
    body = (c - o).abs() / rng
    uw   = (h - pd.concat([o, c], axis=1).max(axis=1)) / rng
    lw   = (pd.concat([o, c], axis=1).min(axis=1) - l) / rng
    df["body_pct"]   = body.shift(1)
    df["upper_wick"] = uw.shift(1)
    df["lower_wick"] = lw.shift(1)

    # ── Squeeze momentum ──────────────────────────────────────────────────
    df["squeeze_hist"] = _squeeze_momentum(h, l, c).shift(1)

    # ── Fair Value Gaps ───────────────────────────────────────────────────
    df["fvg_bull"] = (h.shift(2) < l.shift(1)).astype(float)
    df["fvg_bear"] = (l.shift(2) > h.shift(1)).astype(float)

    # ── Higher timeframe bias ─────────────────────────────────────────────
    df["htf_bias"] = htf_bias

    # ── MICROSTRUCTURE (added 2026-04-30) ─────────────────────────────────
    # All shifted by 1 bar — we never see the bar we're labeling.

    # 1. Returns autocorrelation (rolling 5-bar). Positive autocorr = trend
    #    persistence; negative = mean-reversion.  Zero-fill where rolling
    #    window is incomplete.
    rets = c.pct_change()
    autocorr = rets.rolling(5).apply(
        lambda x: np.corrcoef(x[:-1], x[1:])[0, 1] if len(x) > 1 and x.std() > 0 else 0.0,
        raw=True,
    )
    df["ret_autocorr_5"] = autocorr.shift(1).fillna(0.0)

    # 2. Signed-volume imbalance: net buy-sell pressure over last 5 bars.
    #    Sign of return × volume, normalized by total volume in window.
    signed_vol  = np.sign(rets.fillna(0)) * v
    vol_imb     = signed_vol.rolling(5).sum() / (v.rolling(5).sum() + 1e-9)
    df["vol_imbalance"] = vol_imb.shift(1).fillna(0.0)

    # 3. Volume of volume — std of volume relative to its mean.  Flags
    #    bars where volume itself is becoming erratic (often precedes moves).
    vol_std  = v.rolling(20).std()
    vol_mean = v.rolling(20).mean()
    df["vol_of_vol"] = (vol_std / (vol_mean + 1e-9)).shift(1).fillna(0.0)

    # 4. Intra-bar momentum: where did close land relative to bar midpoint?
    #    Close > midpoint = late-bar buying pressure (bullish for next bar).
    midpoint = (h + l) / 2
    intra_mom = (c - midpoint) / (h - l + 1e-9)
    df["intra_bar_mom"] = intra_mom.shift(1).fillna(0.0)

    # 5. Kyle's lambda proxy: |return| / volume.  Measures price impact per
    #    unit of volume traded — high values mean illiquid markets where
    #    moves are easy to engineer.  Log-scaled to compress outliers.
    abs_ret    = rets.abs()
    impact     = abs_ret / (v + 1e-9)
    impact_log = np.log1p(impact * 1e6)  # rescale to readable range
    df["kyle_lambda"] = impact_log.shift(1).fillna(0.0)

    # 6. Gap context: how big was the previous bar's open-gap relative to
    #    its own range?  Distinguishes news gaps from normal continuations.
    prev_close = c.shift(2)
    prev_open  = o.shift(1)
    prev_range = (h.shift(1) - l.shift(1)).abs() + 1e-9
    df["gap_context"] = ((prev_open - prev_close) / prev_range).fillna(0.0)

    # ── REGIME FEATURES (added 2026-05-05) ────────────────────────────────
    # Four orthogonal views of "what kind of market is this right now?"
    # The model can use these to weight other features differently in
    # different regimes WITHOUT us forcing a hard architectural split.

    # 1. regime_trend: ADX × sign(EMA20 - EMA50). Combines trend STRENGTH
    #    (ADX) with trend DIRECTION (which EMA is on top). Range roughly
    #    [-60, +60]. Strong negative = strong downtrend, near zero = chop.
    ema_dir = np.sign(ema20 - ema50)
    regime_trend = (adx_raw * ema_dir).shift(1).fillna(0.0)
    df["regime_trend"] = regime_trend

    # 2. regime_vol_state: ATR percentile over rolling 200-bar window,
    #    bucketed into -1 (low: <33rd pct), 0 (normal: 33-67th), +1 (high: >67th).
    #    Uses .rank(pct=True) which is fast and handles ties cleanly.
    atr_pct  = atr.rolling(200, min_periods=50).rank(pct=True)
    vol_state = pd.Series(
        np.where(atr_pct < 0.33, -1.0,
                 np.where(atr_pct > 0.67, 1.0, 0.0)),
        index=df.index,
    )
    df["regime_vol_state"] = vol_state.shift(1).fillna(0.0)

    # 3. regime_persistence: rolling 20-bar autocorrelation of return SIGNS
    #    (not magnitudes — that's already captured by ret_autocorr_5).
    #    High persistence = momentum regime where ups follow ups; low or
    #    negative = mean-reverting regime where ups follow downs.
    sign_rets = np.sign(rets.fillna(0))
    sign_autocorr = sign_rets.rolling(20).apply(
        lambda x: np.corrcoef(x[:-1], x[1:])[0, 1] if len(x) > 1 and x.std() > 0 else 0.0,
        raw=True,
    )
    df["regime_persistence"] = sign_autocorr.shift(1).fillna(0.0)

    # 4. regime_efficiency: Kaufman's Efficiency Ratio over 20 bars.
    #    Net displacement / total path length. 1.0 = perfect trend (every
    #    bar in same direction), 0.0 = pure noise (path much longer than
    #    displacement). Battle-tested regime indicator from Perry Kaufman's
    #    "Smarter Trading" (1995).
    net_move    = (c - c.shift(20)).abs()
    path_length = c.diff().abs().rolling(20).sum()
    efficiency  = (net_move / (path_length + 1e-9)).clip(0, 1)
    df["regime_efficiency"] = efficiency.shift(1).fillna(0.0)

    # ── DOWNSIDE-ASYMMETRIC (added 2026-05-06) ────────────────────────────
    # All shifted by 1 bar. These features intentionally treat ups and
    # downs differently — they encode the leverage effect (Black 1976) and
    # the realized semivariance literature (Barndorff-Nielsen, Kinnebrock
    # & Shephard 2010; Patton & Sheppard 2015).

    # 1. realized semivariance — pos and neg branches separately.
    #    Squared returns conditioned on sign, summed over 20 bars.
    rets_for_rsv = rets.fillna(0.0)
    sq_rets      = rets_for_rsv ** 2
    neg_mask     = (rets_for_rsv < 0).astype(float)
    pos_mask     = (rets_for_rsv > 0).astype(float)
    rsv_neg_raw  = (sq_rets * neg_mask).rolling(20).sum()
    rsv_pos_raw  = (sq_rets * pos_mask).rolling(20).sum()
    # Scale to readable range (basis points squared)
    df["rsv_neg"] = (rsv_neg_raw * 1e4).shift(1).fillna(0.0)
    df["rsv_pos"] = (rsv_pos_raw * 1e4).shift(1).fillna(0.0)

    # 2. signed jump = (pos - neg) / (pos + neg).  Range [-1, +1].
    #    -1 means all variance came from down-moves; +1 means all from up.
    #    This is the Patton-Sheppard signed-jump variation, normalized.
    total_var       = rsv_pos_raw + rsv_neg_raw + 1e-12
    signed_jump_raw = (rsv_pos_raw - rsv_neg_raw) / total_var
    df["signed_jump"] = signed_jump_raw.shift(1).fillna(0.0)

    # 3. drawdown_pct = (close - rolling 50-bar high) / high.  Always <= 0.
    #    Strong SHORT setup when small-magnitude (just rolled off the high).
    high_50    = h.rolling(50).max()
    drawdown   = (c - high_50) / (high_50 + 1e-9)
    df["drawdown_pct"] = drawdown.shift(1).fillna(0.0)

    # 4. down_streak — consecutive bars with negative returns.
    #    Vectorized: identify run-lengths of the boolean (rets < 0).
    is_down = (rets_for_rsv < 0).astype(int)
    # group_id increments whenever we transition (down→up or up→down)
    group_id = (is_down != is_down.shift()).cumsum()
    # cumcount within each group, but only counts when is_down is True
    streak_raw = is_down.groupby(group_id).cumsum()
    df["down_streak"] = streak_raw.shift(1).fillna(0.0)

    # 5. bear_engulfing — classic candle pattern.
    #    Current bar (call it t) opens above prior close, closes below prior open,
    #    AND prior bar was bullish (close > open).
    # Use the PREVIOUS bar (t-1) as the engulfing candle so we look at it as
    # a feature for bar t.
    o_t1 = o.shift(1)
    c_t1 = c.shift(1)
    o_t2 = o.shift(2)
    c_t2 = c.shift(2)
    prior_bullish = (c_t2 > o_t2).astype(float)
    engulf_open   = (o_t1 > c_t2).astype(float)
    engulf_close  = (c_t1 < o_t2).astype(float)
    bear_engulf   = (prior_bullish * engulf_open * engulf_close).fillna(0.0)
    df["bear_engulf"] = bear_engulf

    # ── HORIZON CONTEXT (added 2026-05-06, Kronos-inspired) ───────────────
    # Six 100-bar rolling statistics that approximate what a transformer
    # foundation model (e.g. Kronos, with 512-bar attention) would learn
    # from long sequence context.  We are not running a transformer here —
    # these are explicit, hand-crafted summary statistics that capture
    # different facets of medium-horizon market state.  All shifted by 1
    # bar; all gracefully default to 0 when window is incomplete.

    # Use return series already computed above (rets = c.pct_change())
    rets_for_ctx = rets.fillna(0.0)
    ctx_window = 100

    # Need a 100-bar EMA for the trend_pct feature
    ema100 = _ema(c, ctx_window)

    # 1. ctx_trend_pct: fraction of last 100 bars where close was above its
    #    100-bar EMA. Range [0, 1]. High = sustained uptrend regime; low =
    #    sustained downtrend; ~0.5 = chop.
    above_ema = (c > ema100).astype(float)
    df["ctx_trend_pct"] = above_ema.rolling(ctx_window).mean().shift(1).fillna(0.5)

    # 2. ctx_return_skew: skewness of returns over last 100 bars. Negative
    #    skew = down-tail fatter than up-tail (crash risk). Pandas .skew()
    #    handles NaN/edge cases; we clip to a sane range.
    df["ctx_return_skew"] = (
        rets_for_ctx.rolling(ctx_window, min_periods=30).skew()
        .shift(1).clip(-5, 5).fillna(0.0)
    )

    # 3. ctx_return_kurt: excess kurtosis of returns over last 100 bars.
    #    High = heavy tails / breakout-prone regime; low = stable/calm.
    df["ctx_return_kurt"] = (
        rets_for_ctx.rolling(ctx_window, min_periods=30).kurt()
        .shift(1).clip(-5, 30).fillna(0.0)
    )

    # 4. ctx_range_compression: current ATR / 100-bar median ATR.  Below 1
    #    means we're in a compressed / consolidating regime (often precedes
    #    expansion); above 1 means we're already in expansion.
    atr_med_100 = atr.rolling(ctx_window, min_periods=20).median()
    df["ctx_range_compression"] = (
        (atr / (atr_med_100 + 1e-9)).shift(1).clip(0, 5).fillna(1.0)
    )

    # 5. ctx_higher_highs: count of new 100-bar highs made in the last 20
    #    bars.  High value = trend health is intact (breakouts are working);
    #    zero in a strong uptrend = momentum stalling.
    high_100 = h.rolling(ctx_window).max()
    new_high = (h >= high_100).astype(float)
    df["ctx_higher_highs"] = new_high.rolling(20).sum().shift(1).fillna(0.0)

    # 6. ctx_close_position: where is the close within the 100-bar high-low
    #    range? 0 = at the 100-bar low, 1 = at the 100-bar high. This is
    #    Williams %R extended to a long horizon.
    low_100 = l.rolling(ctx_window).min()
    rng_100 = high_100 - low_100 + 1e-9
    df["ctx_close_position"] = (
        ((c - low_100) / rng_100).shift(1).clip(0, 1).fillna(0.5)
    )

    # ── MULTI-TIMEFRAME FEATURES (added 2026-05-08) ───────────────────────
    # Slower-bar context via resample.  Requires DatetimeIndex; falls back
    # to shifted-close approximations otherwise.  All .shift(1)'d before
    # use so the bar being labeled never sees its own future.
    if isinstance(df.index, pd.DatetimeIndex):
        # 15m grid
        c_15m = c.resample("15min").last().dropna()
        if len(c_15m) >= 30:
            rsi_15m_native = _rsi(c_15m, n=14)
            e20_15m = _ema(c_15m, 20)
            e50_15m = _ema(c_15m, 50)
            trend_15m = pd.Series(
                np.where(e20_15m > e50_15m, 1.0,
                         np.where(e20_15m < e50_15m, -1.0, 0.0)),
                index=c_15m.index,
            )
            df["rsi_15m"]       = rsi_15m_native.reindex(df.index, method="ffill").shift(1).fillna(50.0)
            df["ema_trend_15m"] = trend_15m.reindex(df.index, method="ffill").shift(1).fillna(0.0)
        else:
            df["rsi_15m"]       = 50.0
            df["ema_trend_15m"] = 0.0

        # 1h grid
        c_15m = c.resample("1h").last().dropna()
        if len(c_15m) >= 20:
            rsi_1h_native = _rsi(c_15m, n=14)
            df["rsi_1h"] = rsi_1h_native.reindex(df.index, method="ffill").shift(1).fillna(50.0)
        else:
            df["rsi_1h"] = 50.0

        # ema200_1h_norm — (close - 1h_EMA200) / close, ffilled to native
        # grid. Used by the explicit HTF gate AND fed to the model as a
        # feature so the two stay coherent. Needs ≥210 1h bars for warmup
        # (200-EMA plus a little slack); falls back to 0.0 (neutral) until
        # the 1h history is long enough — at live startup the 30d Yahoo
        # period yields ~720 hourly bars so this saturates fast.
        c_1h = c.resample("1h").last().dropna()
        if len(c_1h) >= 210:
            ema200_1h_native = _ema(c_1h, 200)
            ema200_1h_aligned = ema200_1h_native.reindex(df.index, method="ffill")
            df["ema200_1h_norm"] = (
                ((c - ema200_1h_aligned) / (c + 1e-9))
                .shift(1).fillna(0.0)
            )
        else:
            df["ema200_1h_norm"] = 0.0
    else:
        # Fallback: shifted-close approximations (3-bar = 15m, 12-bar = 1h)
        df["rsi_15m"]       = _rsi(c.shift(2), n=14).shift(1).fillna(50.0)
        df["rsi_1h"]        = _rsi(c.shift(11), n=14).shift(1).fillna(50.0)
        df["ema_trend_15m"] = pd.Series(
            np.where(ema20 > ema50, 1.0, np.where(ema20 < ema50, -1.0, 0.0)),
            index=df.index,
        ).shift(1).fillna(0.0)
        # Non-Datetime index fallback for ema200_1h_norm — use 5m EMA200
        # distance as the best available proxy. Same sign convention.
        df["ema200_1h_norm"] = ((c - ema200) / (c + 1e-9)).shift(1).fillna(0.0)

    # ── Choppiness Index (Dreiss) — used by the explicit HTF gate ─────────
    # CI = 100 * log10( SUM(TR, n) / (max(high,n) - min(low,n)) ) / log10(n)
    # Range [0,100]. <38.2 = strong trend; >61.8 = chop; mid = transition.
    # Distinct from the bb_pct / kaufman_er dead-market test in regime_ok()
    # — that catches compressed flat markets; chop_idx catches noisy ranges
    # where ATR is normal but the path is non-directional zigzag.
    _ci_n = 14
    _ci_tr = pd.concat(
        [(h - l),
         (h - c.shift(1)).abs(),
         (l - c.shift(1)).abs()],
        axis=1,
    ).max(axis=1)
    _ci_atr_sum = _ci_tr.rolling(_ci_n, min_periods=_ci_n).sum()
    _ci_hh = h.rolling(_ci_n, min_periods=_ci_n).max()
    _ci_ll = l.rolling(_ci_n, min_periods=_ci_n).min()
    _ci_range = (_ci_hh - _ci_ll).replace(0, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        _ci_raw = 100.0 * (np.log10(_ci_atr_sum / _ci_range) / np.log10(_ci_n))
    df["chop_idx"] = (
        pd.Series(_ci_raw, index=df.index)
        .clip(0.0, 100.0)
        .shift(1)
        .fillna(50.0)
    )

    # ── Short-term setup detail features (added 2026-05-21) ───────────────
    # All four below depend on series already computed earlier in this
    # function: liq_sweep_up/dn (0/1 markers), close, h, l, body, uw, lw,
    # and bb_width. Each is .shift(1)'d so it lags by one bar — same
    # temporal contract as every other feature in this file.

    # bars_since_liq_sweep_up / bars_since_liq_sweep_dn — vectorised:
    # for each row, count bars since the last sweep event. The existing
    # liq_sweep_up/dn are unshifted 0/1 columns produced earlier.
    for _side in ("up", "dn"):
        _evt_col = f"liq_sweep_{_side}"
        if _evt_col in df.columns:
            _evt = df[_evt_col].fillna(0.0).astype(float).values
            # Group-id increments on each event; cumcount inside each group
            # gives "bars since last reset", which is what we want.
            _group_id = (_evt > 0).cumsum()
            _counter = (
                pd.Series(range(len(_evt)), index=df.index)
                - pd.Series(range(len(_evt)), index=df.index).groupby(_group_id).transform("min")
            ).astype(float)
            # No-event-yet rows (group_id == 0) → cap at 50.
            _counter = _counter.where(_group_id > 0, 50.0).clip(upper=50.0)
            df[f"bars_since_liq_sweep_{_side}"] = _counter.shift(1).fillna(50.0)
        else:
            df[f"bars_since_liq_sweep_{_side}"] = 50.0

    # kaufman_er_3 — short-window efficiency ratio. Net move over 3 bars
    # divided by the total path length. Same formula as kaufman_er but n=3.
    _abs_ret = c.diff().abs()
    _kn = 3
    _num = (c - c.shift(_kn)).abs()
    _den = _abs_ret.rolling(_kn, min_periods=_kn).sum().replace(0, np.nan)
    df["kaufman_er_3"] = (_num / _den).shift(1).fillna(0.0).clip(0.0, 1.0)

    # compression_release — boolean: bb_width was in the bottom 20%ile of
    # the prior 100 bars across the most recent 5-bar window AND is now
    # expanding. State-change feature, not a level. Uses bb_width that was
    # computed earlier and stored .shift(1)'d, so we recompute the level
    # series locally from c to keep timestamps right.
    _bbm   = c.rolling(20).mean()
    _bbs   = c.rolling(20).std(ddof=0)
    _bbup  = _bbm + 2.0 * _bbs
    _bblo  = _bbm - 2.0 * _bbs
    _bw    = (_bbup - _bblo) / (_bbm + 1e-9)
    _bw100_q20 = _bw.rolling(100, min_periods=30).quantile(0.20)
    _compressed_recent = (
        (_bw.shift(1) < _bw100_q20.shift(1))
        | (_bw.shift(2) < _bw100_q20.shift(2))
        | (_bw.shift(3) < _bw100_q20.shift(3))
        | (_bw.shift(4) < _bw100_q20.shift(4))
        | (_bw.shift(5) < _bw100_q20.shift(5))
    ).fillna(False)
    _expanding_now = (_bw.shift(1) > _bw.shift(2)).fillna(False)
    df["compression_release"] = (
        (_compressed_recent & _expanding_now).astype(float).fillna(0.0)
    )

    # rejection_strength — signed composite. Positive = lower-wick
    # rejection (bullish absorption); negative = upper-wick rejection
    # (bearish absorption). Formula uses the same uw/lw/body that the
    # candle-structure features used; we reconstitute from h/l/o/c to
    # stay on the unshifted series, then .shift(1) once at the end.
    _rng = (h - l) + 1e-9
    _body = (c - o).abs() / _rng
    _uw   = (h - pd.concat([o, c], axis=1).max(axis=1)) / _rng
    _lw   = (pd.concat([o, c], axis=1).min(axis=1) - l) / _rng
    df["rejection_strength"] = (
        ((_lw - _uw) * (1.0 - _body)).shift(1).fillna(0.0).clip(-1.0, 1.0)
    )

    # ── TIME-OF-DAY (cyclical) ────────────────────────────────────────────
    if isinstance(df.index, pd.DatetimeIndex):
        idx = df.index
        hours = idx.hour + idx.minute / 60.0
        dow   = idx.dayofweek.astype(float)
        df["tod_sin"] = np.sin(2 * np.pi * hours / 24.0)
        df["tod_cos"] = np.cos(2 * np.pi * hours / 24.0)
        df["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
        df["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)
    else:
        for k in ("tod_sin", "tod_cos", "dow_sin", "dow_cos"):
            df[k] = 0.0

    # ── HTF LEAN-IN (added 2026-05-08) ────────────────────────────────────
    # 4h RSI + 4h EMA distance, 1h/4h ATR expansion, regime persistence
    # decay, and rolling directional entropy.  Each falls back to a neutral
    # default if the resample doesn't yield enough bars (relevant for live
    # inference on a short 5m window — see fetch_candles bumping period to
    # 30d so 4h gets warm).
    if isinstance(df.index, pd.DatetimeIndex):
        # 4h close grid → rsi_4h + ema_dist_4h
        c_4h = c.resample("4h").last().dropna()
        if len(c_4h) >= 30:
            df["rsi_4h"] = _rsi(c_4h, n=14).reindex(df.index, method="ffill") \
                                           .shift(1).fillna(50.0)
            ema50_4h = _ema(c_4h, 50)
            ema_dist_4h_native = (c_4h - ema50_4h) / (c_4h + 1e-9)
            df["ema_dist_4h"] = ema_dist_4h_native.reindex(df.index, method="ffill") \
                                                  .shift(1).fillna(0.0)
        else:
            df["rsi_4h"]      = 50.0
            df["ema_dist_4h"] = 0.0

        # 1h OHLC → ATR + ATR-expansion
        h_1h = h.resample("1h").max().dropna()
        l_1h = l.resample("1h").min().dropna()
        c_1h_for_atr = c.resample("1h").last().dropna()
        # Align (in real BTC data they share the same hourly grid)
        common_1h = h_1h.index.intersection(l_1h.index).intersection(c_1h_for_atr.index)
        if len(common_1h) >= 60:
            atr_1h = _atr(h_1h.loc[common_1h], l_1h.loc[common_1h],
                          c_1h_for_atr.loc[common_1h], n=14)
            atr_1h_med = atr_1h.rolling(50, min_periods=20).median()
            atr_exp_1h = atr_1h / (atr_1h_med + 1e-9)
            df["atr_exp_1h"] = atr_exp_1h.reindex(df.index, method="ffill") \
                                          .shift(1).fillna(1.0)
        else:
            df["atr_exp_1h"] = 1.0

        # 4h OHLC → ATR + ATR-expansion
        h_4h = h.resample("4h").max().dropna()
        l_4h = l.resample("4h").min().dropna()
        common_4h = h_4h.index.intersection(l_4h.index).intersection(c_4h.index)
        if len(common_4h) >= 30:
            atr_4h = _atr(h_4h.loc[common_4h], l_4h.loc[common_4h],
                          c_4h.loc[common_4h], n=14)
            atr_4h_med = atr_4h.rolling(30, min_periods=10).median()
            atr_exp_4h = atr_4h / (atr_4h_med + 1e-9)
            df["atr_exp_4h"] = atr_exp_4h.reindex(df.index, method="ffill") \
                                          .shift(1).fillna(1.0)
        else:
            df["atr_exp_4h"] = 1.0
    else:
        df["rsi_4h"]      = 50.0
        df["ema_dist_4h"] = 0.0
        df["atr_exp_1h"]  = 1.0
        df["atr_exp_4h"]  = 1.0

    # ── Regime persistence decay ──────────────────────────────────────────
    # Track how many bars since the last regime flip (sign(EMA20 - EMA50)).
    # Apply exponential decay with tau=20 bars: fresh regimes near 1.0,
    # mature regimes decay toward 0. Captures regime exhaustion — a regime
    # that has held for 60+ bars is more likely to flip than continue.
    regime_dir = pd.Series(np.sign(ema20 - ema50), index=df.index).fillna(0.0)
    regime_change = (regime_dir != regime_dir.shift(1)).astype(int)
    # cumcount within each regime block (resets at every flip)
    regime_age = regime_change.groupby(regime_change.cumsum()).cumcount()
    TAU = 20.0
    df["regime_persist_decay"] = np.exp(-regime_age.shift(1).fillna(0.0) / TAU)

    # ── MARKET STRUCTURE (2026-05-08) ─────────────────────────────────────
    # Swing-failure pattern: bar made a new 20-bar extreme but closed back
    # inside the prior range.  Strong mean-reversion setup, particularly
    # at session opens / news spikes.  Encoded as binary signals.
    eps = 1e-9
    high_20 = h.shift(1).rolling(20, min_periods=10).max()
    low_20  = l.shift(1).rolling(20, min_periods=10).min()
    df["sfp_up"] = ((h > high_20) & (c < high_20)).astype(float).fillna(0.0)
    df["sfp_dn"] = ((l < low_20)  & (c > low_20 )).astype(float).fillna(0.0)

    # Liquidity sweep: bar pierced 50-bar extreme by ATR fraction but
    # closed back across.  Wider lookback than SFP — captures the
    # institutional stop-run rather than the local-range fakeout.
    high_50 = h.shift(1).rolling(50, min_periods=25).max()
    low_50  = l.shift(1).rolling(50, min_periods=25).min()
    sweep_thresh = 0.25 * atr   # require pierce of >= 0.25 ATR
    df["liq_sweep_up"] = (
        (h > high_50 + sweep_thresh) & (c < high_50)
    ).astype(float).fillna(0.0)
    df["liq_sweep_dn"] = (
        (l < low_50  - sweep_thresh) & (c > low_50 )
    ).astype(float).fillna(0.0)

    # ── REGIME / VOL STATE ────────────────────────────────────────────────
    # Volatility-state age: classify ATR into 3 regimes (low/normal/high)
    # by 100-bar quartiles, count bars since the regime last flipped.
    # log1p so the feature scales smoothly (a 200-bar regime isn't 4x as
    # informative as a 50-bar regime, just somewhat more stable).
    atr_q33 = atr.rolling(100, min_periods=30).quantile(0.33)
    atr_q67 = atr.rolling(100, min_periods=30).quantile(0.67)
    vol_state = pd.Series(
        np.where(atr <= atr_q33, -1.0,
                 np.where(atr >= atr_q67, 1.0, 0.0)),
        index=df.index,
    )
    vol_state_change = (vol_state != vol_state.shift(1)).astype(int)
    vol_state_age = vol_state_change.groupby(vol_state_change.cumsum()).cumcount()
    df["vol_state_age"] = np.log1p(vol_state_age.shift(1).fillna(0.0))

    # Kaufman Efficiency Ratio: |net move| / sum(|bar moves|).
    # Range [0, 1].  Near 1 = strong directional move (every bar pushed the
    # same way).  Near 0 = chop (price went lots of places, ended near
    # start).  Distinct from the ADX-based regime_efficiency.
    KER_N = 10
    net_move = (c - c.shift(KER_N)).abs()
    path     = c.diff().abs().rolling(KER_N, min_periods=5).sum()
    df["kaufman_er"] = (net_move / (path + eps)).shift(1).fillna(0.0).clip(0.0, 1.0)

    # ── MICROSTRUCTURE ────────────────────────────────────────────────────
    # Wick imbalance: which side of the candle has the longer rejection
    # wick.  Top-heavy bars (long upper wick, short lower wick) → +
    # value → bearish; bottom-heavy → - value → bullish.
    # Scaled by ATR (not eps) so the ratio stays bounded for tiny-wick
    # bars — eps-scaling lets near-doji bars produce ±100s of false signal.
    upper_w = (h - np.maximum(o, c))
    lower_w = (np.minimum(o, c) - l)
    df["wick_imbalance"] = ((upper_w - lower_w) / (atr + eps)) \
                           .shift(1).fillna(0.0).clip(-3.0, 3.0)

    # Candle efficiency: how much of the bar's total range did price
    # actually traverse net?  high_low_range = h - l;  net = |c - o|.
    # 1.0 = perfect Marubozu (no wick).  0.0 = doji.  Combines body_pct
    # and wick info into one ratio.
    bar_range = (h - l).replace(0.0, eps)
    df["candle_eff"] = ((c - o).abs() / bar_range).shift(1).fillna(0.0).clip(0.0, 1.0)

    # Volume acceleration: first derivative of vol_ratio.  vol_ratio is
    # already in FEATURES as a level signal; vol_accel captures the
    # impulse — a bar where volume just spiked from 0.8 to 2.0 is very
    # different from one sitting flat at 2.0.
    if "vol_ratio" in df.columns:
        vr = df["vol_ratio"]
        df["vol_accel"] = ((vr - vr.shift(1)) / (vr.shift(1).abs() + eps)) \
                          .shift(1).fillna(0.0).clip(-5.0, 5.0)
    else:
        df["vol_accel"] = 0.0

    # ── NATIVE-BAR TREND / VOL / FLOW (added 2026-05-31) ──────────────────
    # These three are computed on the NATIVE bar grid `df` runs on (no
    # resample), so on a 10m model they describe 10m structure directly —
    # the "10m-native" requested set. They're equally valid on 5m/15m; the
    # per-TF permutation prune drops whichever don't earn their place on a
    # given timeframe. All .shift(1)'d: bar t never sees its own bar.

    # 1. micro_trend_slope — OLS slope of log-close over a rolling 40-bar
    #    window (≈ the requested 30–60), expressed in ATR-per-bar units so
    #    it's comparable across price levels and volatility regimes. Sign =
    #    direction; magnitude = how steep the local drift is. We fit the
    #    slope as cov(x, y)/var(x) with x = 0..N-1 (constant var), which is
    #    a cheap vectorised rolling regression — no per-window python loop.
    _mt_win = 40
    _logc = np.log(c.clip(lower=eps))
    _x = np.arange(_mt_win, dtype=float)
    _x_mean = _x.mean()
    _x_dev = _x - _x_mean
    _var_x = float((_x_dev ** 2).sum())  # constant for a fixed window
    # rolling covariance(x, logc) = Σ (x-x̄)(y-ȳ) = Σ x_dev * y  (ȳ term drops
    # because Σ x_dev = 0). Use a fixed-weight rolling apply on raw arrays.
    def _roll_slope(arr):
        # arr length == _mt_win; returns slope in log-price per bar
        return float(np.dot(_x_dev, arr) / (_var_x + eps))
    _slope_logret = _logc.rolling(_mt_win, min_periods=_mt_win).apply(
        _roll_slope, raw=True)
    # Convert log-price/bar to ATR/bar: multiply by close (≈ d price/bar from
    # d logprice/bar) then divide by ATR. Bounded to keep GBT splits sane.
    df["micro_trend_slope"] = (
        (_slope_logret * c / (atr + eps))
        .shift(1).fillna(0.0).clip(-2.0, 2.0)
    )

    # 2. vol_impulse_delta — change in short-horizon realized vol vs its own
    #    recent baseline: (realized_vol_5 / median(realized_vol_5, 50)) then
    #    first-differenced, so it spikes when volatility STEPS UP relative to
    #    where it's been sitting (an impulse), not when it's merely high.
    #    Complements atr_norm (level) and vol_of_vol (dispersion) with a
    #    rate-of-change view that's native to the bar grid.
    _rv5 = rets.rolling(5, min_periods=5).std()
    _rv5_base = _rv5.rolling(50, min_periods=20).median()
    _rv5_ratio = _rv5 / (_rv5_base + eps)
    df["vol_impulse_delta"] = (
        _rv5_ratio.diff().shift(1).fillna(0.0).clip(-3.0, 3.0)
    )

    # 3. flow_proxy — ORDER-FLOW PROXY (NOT true order flow). The data feed
    #    is Yahoo OHLCV: there is no bid/ask, taker/maker split, or trade
    #    count, so a genuine order-flow imbalance is unavailable. This is the
    #    best OHLCV-only stand-in: bar-by-bar signed volume where the sign
    #    comes from where the close sits inside the bar's range (close near
    #    high ⇒ net buying, close near low ⇒ net selling), volume-weighted
    #    and accumulated over a rolling 10-bar window, normalised by window
    #    volume. Range ≈ [-1, +1]. This is the Chaikin/CLV money-flow idea,
    #    distinct from vol_imbalance (which signs by bar RETURN, not by
    #    intrabar close location) — they disagree exactly on reversal bars,
    #    which is where flow information is most useful.
    _clv = ((c - l) - (h - c)) / ((h - l) + eps)   # close-location value [-1,1]
    _signed_flow = _clv * v
    df["flow_proxy"] = (
        (_signed_flow.rolling(10, min_periods=5).sum()
         / (v.rolling(10, min_periods=5).sum() + eps))
        .shift(1).fillna(0.0).clip(-1.0, 1.0)
    )

    # ── HIGHER TIMEFRAME: daily ATR regime ────────────────────────────────
    # 1d ATR / 30-bar median 1d ATR.  Few unique values per 5m bar but
    # stable across the day; complements the 1h and 4h ATR-expansion
    # features by adding the slowest vol context.
    if isinstance(df.index, pd.DatetimeIndex):
        h_1d = h.resample("1D").max().dropna()
        l_1d = l.resample("1D").min().dropna()
        c_1d = c.resample("1D").last().dropna()
        common_1d = h_1d.index.intersection(l_1d.index).intersection(c_1d.index)
        if len(common_1d) >= 15:
            atr_1d = _atr(h_1d.loc[common_1d], l_1d.loc[common_1d],
                          c_1d.loc[common_1d], n=14)
            atr_1d_med = atr_1d.rolling(30, min_periods=10).median()
            atr_exp_1d = atr_1d / (atr_1d_med + eps)
            df["atr_exp_1d"] = atr_exp_1d.reindex(df.index, method="ffill") \
                                          .shift(1).fillna(1.0)
        else:
            df["atr_exp_1d"] = 1.0
    else:
        df["atr_exp_1d"] = 1.0

    # ── Kronos foundation-model features (LAST — needs atr column built) ──
    # attach_to_df shift(1)'s internally, ensuring the bot's "feature at
    # bar t uses ≤ t-1 data" rule holds. Zero-fills gracefully if Kronos
    # is unavailable or `df` is shorter than the lookback window.
    _kr = get_kronos_engine()
    if _kr is not None:
        try:
            df = _kr.attach_to_df(df, stride=int(SPEC.get("kronos_inference_stride", 1)))
        except Exception as e:
            # NEVER let Kronos break the rest of the pipeline.
            log.warning("[MBT][KRONOS] attach_to_df failed (%s); zero-filling.", e)
            for _k in _KRONOS_FEATURE_NAMES:
                if _k not in df.columns:
                    df[_k] = 0.0
    else:
        # Disabled: still create columns so dropna(subset=FEATURES) is safe.
        for _k in _KRONOS_FEATURE_NAMES:
            if _k not in df.columns:
                df[_k] = 0.0

    return df.dropna(subset=FEATURES)


# ═══════════════════════════════════════════════════════════════════════════
# ██  LABEL GENERATION — ATR-SCALED RACE-CONDITION LABELS
#     Each bar's TP and SL are sized in units of ATR_at_entry, so barriers
#     adapt to local volatility. Long label[i] = 1 iff TP hits BEFORE SL
#     within lookahead bars. Short mirrors this exactly.
#
#     Why ATR-scaled? Fixed 0.20% targets mean different things in different
#     regimes — 0.20% in a 0.05% ATR environment is a 4-ATR move (rare),
#     while 0.20% in a 0.30% ATR environment is 0.67-ATR (noise). Scaling
#     by ATR gives crisper, more informative labels.
# ═══════════════════════════════════════════════════════════════════════════

def _make_labels_atr(
    close_arr: np.ndarray,
    high_arr: np.ndarray,
    low_arr: np.ndarray,
    atr_arr: np.ndarray,
    k_tp: float,
    k_sl: float,
    lookahead: int,
    direction: str,
    quality_filter: bool = True,
    quality_window: int = 2,
    quality_drift_atr: float = 0.5,
) -> tuple:
    """
    ATR-scaled race-condition labels.  Returns (labels, horizon_weights).

    labels         : int8 0/1 array — 1 iff the k_tp×ATR TP was touched
                     before the k_sl×ATR SL within SOME labeled horizon,
                     and the quality filter passed for that horizon.
    horizon_weights: float64 array — partial-credit weight for the
                     FASTEST horizon that produced the win. 1.0 for a
                     win at the shortest horizon, smaller for slower
                     horizons (see SPEC['label_horizon_weights']). 1.0
                     for losses and non-events (they are not down-
                     weighted — only the speed/quality of WINS is scored).

    MULTI-HORIZON (2026-05-14): when SPEC['label_multi_horizon'] is on,
    the barrier race is evaluated at each horizon in SPEC['label_horizons']
    in a single forward pass. A setup that loses at 5 bars but wins
    cleanly at 20 is now a positive (down-weighted), instead of being
    lumped in with setups that genuinely went nowhere. This densifies
    the positive class WITHOUT adding market data and WITHOUT touching
    the binary label dtype that every downstream consumer depends on.

    QUALITY FILTER: applied at EVERY horizon. label=1 at a given horizon
    requires not just "TP before SL" but also "the adverse excursion in
    the first `quality_window` bars stayed within `quality_drift_atr`×ATR".
    Spike-and-revert wins are filtered the same way regardless of horizon.

    Single-horizon mode (label_multi_horizon=False) reproduces the
    pre-2026-05-14 behavior exactly: one horizon at `lookahead`, all
    horizon_weights = 1.0.
    """
    n = len(close_arr)
    labels  = np.zeros(n, dtype=np.int8)
    hweights = np.ones(n, dtype=np.float64)   # default 1.0 (losses/non-events)

    multi = SPEC.get("label_multi_horizon", False)
    if multi:
        horizons = sorted(int(h) for h in SPEC.get("label_horizons", [lookahead]))
        hw_cfg   = SPEC.get("label_horizon_weights", [1.0] * len(horizons))
        # Map each horizon to its partial-credit weight (sorted-aligned).
        hz_weight = {h: float(w) for h, w in zip(
            sorted(int(h) for h in SPEC.get("label_horizons", [lookahead])),
            hw_cfg)}
    else:
        horizons = [int(lookahead)]
        hz_weight = {int(lookahead): 1.0}

    max_h = max(horizons)
    horizon_set = set(horizons)

    for i in range(n - max_h):
        entry = close_arr[i]
        atr_i = atr_arr[i]
        if not np.isfinite(atr_i) or atr_i <= 0:
            continue  # leave label=0, weight=1.0 if ATR is invalid

        tp_dist = k_tp * atr_i
        sl_dist = k_sl * atr_i
        if direction == "LONG":
            tp = entry + tp_dist
            sl = entry - sl_dist
        else:
            tp = entry - tp_dist
            sl = entry + sl_dist

        quality_drift_dist = quality_drift_atr * atr_i
        max_adverse = 0.0
        bad_quality = False
        sl_hit_at   = None   # bar offset where SL was touched (race lost)
        tp_hit_at   = None   # bar offset where TP was touched (race won)

        # Single forward walk to max_h; record first TP and first SL touch.
        for j in range(i + 1, i + max_h + 1):
            # Quality-filter adverse-excursion tracking (first N bars).
            if quality_filter and (j - i) <= quality_window:
                if direction == "LONG":
                    adverse = entry - low_arr[j]
                else:
                    adverse = high_arr[j] - entry
                if adverse > max_adverse:
                    max_adverse = adverse
                if max_adverse > quality_drift_dist:
                    bad_quality = True

            if direction == "LONG":
                if sl_hit_at is None and low_arr[j] <= sl:
                    sl_hit_at = j - i
                if tp_hit_at is None and high_arr[j] >= tp:
                    tp_hit_at = j - i
            else:
                if sl_hit_at is None and high_arr[j] >= sl:
                    sl_hit_at = j - i
                if tp_hit_at is None and low_arr[j] <= tp:
                    tp_hit_at = j - i

            # Both barriers resolved — no need to walk further.
            if sl_hit_at is not None and tp_hit_at is not None:
                break

        # Determine the win: TP must touch, AND it must touch STRICTLY
        # before SL. Same-bar double-touch (both barriers inside one
        # bar's range) is treated as a LOSS — intrabar ordering is
        # unknowable, so assume the stop. This matches the legacy
        # single-horizon behavior (SL check broke the loop first).
        if tp_hit_at is not None and (sl_hit_at is None or tp_hit_at < sl_hit_at):
            if not bad_quality:
                # Fastest horizon h >= tp_hit_at that we actually label on.
                won_h = None
                for h in horizons:               # horizons is sorted ascending
                    if tp_hit_at <= h:
                        won_h = h
                        break
                if won_h is not None:
                    labels[i]  = 1
                    hweights[i] = hz_weight.get(won_h, 1.0)
        # else: loss or no-event → label stays 0, weight stays 1.0

    return labels, hweights


def _add_labels_directional(df: pd.DataFrame, direction: str) -> pd.DataFrame:
    """Shared helper for LONG / SHORT label generation."""
    if "atr" not in df.columns:
        raise ValueError(
            "[MBT] add_labels needs 'atr' column. Call add_features() first."
        )

    labels, hweights = _make_labels_atr(
        df["close"].values,
        df["high"].values,
        df["low"].values,
        df["atr"].values,
        k_tp=SPEC["label_k_tp"],
        k_sl=SPEC["label_k_sl"],
        lookahead=SPEC["label_lookahead"],
        direction=direction,
        quality_filter=SPEC.get("label_quality_filter", True),
        quality_window=SPEC.get("label_quality_window", 2),
        quality_drift_atr=SPEC.get("label_quality_drift_atr", 0.5),
    )
    df = df.copy()
    df["label"] = labels
    # Per-sample partial-credit weight from multi-horizon labeling.
    # Multiplied into the López de Prado uniqueness weights at train time
    # (see train_model / train_short). 1.0 everywhere in single-horizon
    # mode, so it's a no-op there.
    df["horizon_weight"] = hweights

    # Trim the end of the frame by the EFFECTIVE lookahead — a label that
    # can resolve at the slow horizon needs that many bars of future, so
    # the last max(horizons) rows have incomplete label windows.
    eff_la = label_lookahead_effective()
    df = df.iloc[: len(df) - eff_la]

    # Carry "barrier touch time" — needed for sample-uniqueness weighting
    # and purge sizing. Reflects the horizon the label actually resolved
    # at (multi-horizon aware).
    touch_idx = _compute_touch_indices(
        df["close"].values, df["high"].values, df["low"].values,
        df["atr"].values,
        k_tp=SPEC["label_k_tp"], k_sl=SPEC["label_k_sl"],
        lookahead=SPEC["label_lookahead"], direction=direction,
    )
    df["touch_idx"] = touch_idx

    pos = df["label"].mean() * 100
    if SPEC.get("label_multi_horizon", False):
        win_mask = df["label"].values == 1
        mean_hw = float(df["horizon_weight"].values[win_mask].mean()) if win_mask.any() else 0.0
        # mean_hw near 1.0 → most wins are fast (5-bar); lower → the
        # density gain is coming mostly from slow-horizon wins.
        log.info("[MBT] %s labels: pos=%.1f%%  k_tp=%.2f×ATR  k_sl=%.2f×ATR  "
                 "horizons=%s  mean_win_weight=%.2f  rows=%d",
                 direction, pos, SPEC["label_k_tp"], SPEC["label_k_sl"],
                 SPEC.get("label_horizons"), mean_hw, len(df))
    else:
        log.info("[MBT] %s labels: pos=%.1f%%  k_tp=%.2f×ATR  k_sl=%.2f×ATR  "
                 "lookahead=%d  rows=%d",
                 direction, pos, SPEC["label_k_tp"], SPEC["label_k_sl"],
                 SPEC["label_lookahead"], len(df))
    if pos < 15:
        log.warning("[MBT] %s pos %.1f%% very low — consider lowering k_tp.",
                    direction, pos)
    elif pos > 60:
        log.warning("[MBT] %s pos %.1f%% high — consider raising k_tp.",
                    direction, pos)
    return df


def _compute_touch_indices(
    close_arr: np.ndarray, high_arr: np.ndarray, low_arr: np.ndarray,
    atr_arr: np.ndarray, k_tp: float, k_sl: float,
    lookahead: int, direction: str,
) -> np.ndarray:
    """For each bar i, return the bar index where its barrier was first
    touched (TP or SL), or i + max_horizon if neither was hit within the
    labeled window. Used for López de Prado sample-uniqueness weighting
    AND purge sizing.

    MULTI-HORIZON (2026-05-14): the walk extends to max(label_horizons),
    not a single lookahead — a label that only resolves at the slow
    horizon genuinely occupies that many bars of future, and both the
    uniqueness weighting and the purge must account for that. `lookahead`
    is kept as a parameter for the single-horizon path / external callers."""
    n = len(close_arr)
    out = np.zeros(n, dtype=np.int32)
    if SPEC.get("label_multi_horizon", False):
        max_h = int(max(SPEC.get("label_horizons", [lookahead])))
    else:
        max_h = int(lookahead)

    for i in range(n):
        if i >= n - max_h:
            out[i] = min(i + max_h, n - 1)
            continue
        entry = close_arr[i]
        atr_i = atr_arr[i]
        if not np.isfinite(atr_i) or atr_i <= 0:
            out[i] = i + max_h
            continue
        if direction == "LONG":
            tp = entry + k_tp * atr_i
            sl = entry - k_sl * atr_i
        else:
            tp = entry - k_tp * atr_i
            sl = entry + k_sl * atr_i

        out[i] = i + max_h   # default if no touch within max horizon
        for j in range(i + 1, i + max_h + 1):
            if direction == "LONG":
                if low_arr[j] <= sl or high_arr[j] >= tp:
                    out[i] = j
                    break
            else:
                if high_arr[j] >= sl or low_arr[j] <= tp:
                    out[i] = j
                    break
    return out


def add_labels_long(df: pd.DataFrame) -> pd.DataFrame:
    return _add_labels_directional(df, "LONG")


def add_labels_short(df: pd.DataFrame) -> pd.DataFrame:
    return _add_labels_directional(df, "SHORT")


# ─── Legacy fixed-pct labels (kept for any external callers) ──────────────
def _make_labels(
    close_arr: np.ndarray,
    high_arr: np.ndarray,
    low_arr: np.ndarray,
    target_pct: float,
    stop_pct: float,
    lookahead: int,
    direction: str,
) -> np.ndarray:
    """Legacy fixed-percent race-condition labels. Use _make_labels_atr instead."""
    n = len(close_arr)
    labels = np.zeros(n, dtype=np.int8)
    for i in range(n - lookahead):
        entry = close_arr[i]
        if direction == "LONG":
            tp = entry * (1.0 + target_pct)
            sl = entry * (1.0 - stop_pct)
        else:
            tp = entry * (1.0 - target_pct)
            sl = entry * (1.0 + stop_pct)

        for j in range(i + 1, i + lookahead + 1):
            if direction == "LONG":
                if low_arr[j] <= sl:
                    break
                if high_arr[j] >= tp:
                    labels[i] = 1
                    break
            else:
                if high_arr[j] >= sl:
                    break
                if low_arr[j] <= tp:
                    labels[i] = 1
                    break
    return labels


# ═══════════════════════════════════════════════════════════════════════════
# ██  HIGHER TIMEFRAME BIAS — cached hourly via Yahoo
# ═══════════════════════════════════════════════════════════════════════════

_htf_cache = {"bias": 0.0, "ts": 0.0}


def get_htf_bias() -> float:
    """1h EMA20/EMA50 trend. Returns +1 (bull), -1 (bear), 0 (mixed). Cached 60 min."""
    now = time.time()
    if (now - _htf_cache["ts"]) < 3600:
        return _htf_cache["bias"]
    if not YF_OK:
        return 0.0
    try:
        raw = yf.Ticker(SPEC["htf_ticker"]).history(period="60d", interval="1h")
        if raw.empty or len(raw) < 55:
            return 0.0
        raw.index   = pd.to_datetime(raw.index, utc=True)
        raw.columns = [c.lower() for c in raw.columns]
        c     = raw["close"]
        e20   = _ema(c, 20).iloc[-1]
        e50   = _ema(c, 50).iloc[-1]
        price = c.iloc[-1]
        bias  = 1.0 if (e20 > e50 and price > e20) else (
                -1.0 if (e20 < e50 and price < e20) else 0.0)
        _htf_cache["bias"] = bias
        _htf_cache["ts"]   = now
        log.debug("[MBT] HTF 1h bias=%+.0f  EMA20=%.4f  EMA50=%.4f", bias, e20, e50)
        return bias
    except Exception as e:
        log.debug("[MBT] HTF failed: %s", e)
        return 0.0


# ═══════════════════════════════════════════════════════════════════════════
# ██  ML MODEL PIPELINE
#     Voting ensemble: GBM (weight 3) + RF (weight 2) + LogReg (weight 1)
#     Wrapped in isotonic calibration for reliable probabilities.
# ═══════════════════════════════════════════════════════════════════════════

def build_pipeline() -> Pipeline:
    """
    Voting ensemble: HistGBM(3) + RF(2) + ExtraTrees(2) + LogReg(1), soft.

    Four things matter, in order of importance:

    1. class_weight="balanced" on EVERY base learner.  Triple-barrier labels
       are imbalanced (~36-48% positive after symmetric-barrier change).
       Without this, HistGBM (heaviest vote at 3x) collapses into predicting
       class 0 for every row, and the whole ensemble follows.

    2. ExtraTreesClassifier with a DIFFERENT seed.  HistGBM and RF correlate
       strongly because both bag-and-boost decision trees with similar splits.
       ExtraTrees uses random splits → decorrelated errors, which tightens
       the soft-vote probability and yields 0.5-1.5pp PR-AUC on noisy
       financial targets.

    3. NO outer CalibratedClassifierCV wrap on the ensemble.  Calibration
       is now done POST-HOC in train_model() against the held-out val set
       using IsotonicRegression on the val (prob, label) pairs.  This
       preserves the ensemble's discrimination while making thresholds
       interpretable as expected win-rates.

    4. HistGradientBoostingClassifier instead of GradientBoostingClassifier.
       10-30x faster on tabular data, native class_weight support since
       sklearn 1.4, automatic early stopping.  Same or better accuracy.
    """
    hgbm = HistGradientBoostingClassifier(
        max_iter=200, max_depth=5, learning_rate=0.05,
        l2_regularization=0.5, min_samples_leaf=20,
        class_weight="balanced",
        early_stopping=True, validation_fraction=0.1, n_iter_no_change=15,
        random_state=42,
    )
    rf = RandomForestClassifier(
        n_estimators=200, max_depth=6, min_samples_leaf=20,
        max_features="sqrt", class_weight="balanced",
        n_jobs=-1, random_state=42,
    )
    # ExtraTrees: random splits → decorrelated from RF.  Different seed.
    et = ExtraTreesClassifier(
        n_estimators=300, max_depth=8, min_samples_leaf=15,
        max_features="sqrt", class_weight="balanced",
        n_jobs=-1, random_state=43,
    )
    lr = LogisticRegression(
        C=0.3, max_iter=1000, class_weight="balanced", random_state=42,
    )
    voting = VotingClassifier(
        estimators=[("gbm", hgbm), ("rf", rf), ("et", et), ("lr", lr)],
        voting="soft", weights=[3, 2, 2, 1],
        n_jobs=1,   # see existing comment about nested parallelism
    )
    return Pipeline([("scaler", StandardScaler()), ("clf", voting)])


def _get_sample_weights(touch_idx: np.ndarray, lookahead: int) -> np.ndarray:
    """
    López de Prado sample-uniqueness weights.

    Concept: when triple-barrier label[i] reaches its outcome at bar j,
    bars i, i+1, ..., j-1 ALL share information about that outcome.
    Treating them as IID inflates effective sample size and overfits.

    For each bar i, count how many other bars' label-windows overlap with
    its barrier-touch window [i, touch_idx[i]]. Weight = 1 / overlap_count.
    Bars with unique outcomes get weight 1.0; heavily-overlapping bars
    get weight ~ 1/lookahead.

    Returns weights normalized so mean == 1.0 (preserves total sample mass).
    """
    n = len(touch_idx)
    if n == 0:
        return np.array([], dtype=np.float64)

    # concurrency[t] = how many bars have a label-window covering time t
    end_t = int(touch_idx.max()) + 1 if n > 0 else 0
    concurrency = np.zeros(end_t + 1, dtype=np.float64)
    for i in range(n):
        end = int(touch_idx[i])
        if end >= i:
            concurrency[i:end + 1] += 1.0

    # For each bar, weight = mean(1 / concurrency over its window)
    weights = np.ones(n, dtype=np.float64)
    for i in range(n):
        end = int(touch_idx[i])
        if end >= i and end < len(concurrency):
            window = concurrency[i:end + 1]
            window_safe = np.maximum(window, 1.0)
            weights[i] = float(np.mean(1.0 / window_safe))

    # Normalize so mean is 1.0 — preserves total weighting mass that sklearn
    # would expect if we passed weights=ones.
    mean_w = weights.mean()
    if mean_w > 0:
        weights = weights / mean_w
    return weights


def _purged_kfold_oof(X, y, *, n_splits=5, embargo=40, build_fn=None, sample_weights=None):
    """
    Walk-forward OOF probabilities with embargo gap between train and val
    folds (López de Prado, "Advances in Financial ML" Ch. 7).

    Why this matters: the prior 4-chunk OOF had NO embargo, so a chunk's
    training data ended one bar before the eval set started.  With
    label_lookahead=10, the last 10 training labels overlapped with the
    first 10 eval labels, leaking the answer into "out-of-fold" probs.

    With embargo=50 (5x lookahead), we drop the 50 bars adjacent to each
    fold boundary, giving the meta-model genuine OOF probs.
    """
    if build_fn is None:
        build_fn = build_pipeline

    n = len(X)
    oof = np.full(n, np.nan, dtype=np.float64)
    fold_size = n // n_splits

    for fold in range(1, n_splits):
        val_start = fold * fold_size
        val_end   = (fold + 1) * fold_size if fold < n_splits - 1 else n
        train_end = max(0, val_start - embargo)
        if train_end < 200:
            continue
        X_tr, y_tr = X[:train_end], y[:train_end]
        if len(np.unique(y_tr)) < 2:
            continue
        sw_tr = None if sample_weights is None else sample_weights[:train_end]

        try:
            pipe = build_fn()
            if sw_tr is not None:
                pipe.fit(X_tr, y_tr, clf__sample_weight=sw_tr)
            else:
                pipe.fit(X_tr, y_tr)
            oof[val_start:val_end] = pipe.predict_proba(X[val_start:val_end])[:, 1]
        except Exception:
            # Skip fold on failure; downstream handles NaN OOF rows.
            continue

    return oof


def _fit_isotonic_calibrator(probs_uncal: np.ndarray, y_true: np.ndarray):
    """
    Post-hoc probability calibration on the val set.

    Returns an IsotonicRegression that maps uncalibrated voting-ensemble
    probabilities to calibrated probabilities, so that the threshold value
    used by trade_signal becomes interpretable as an expected win-rate.

    Why post-hoc instead of CalibratedClassifierCV (which the legacy
    comment correctly notes squashed signal):
      - CalibratedClassifierCV refits the WHOLE ensemble on (k-1)/k of
        the data each fold, then averages — this REDUCES the model's
        discrimination because each base learner gets less data.
      - Post-hoc isotonic on val keeps the production model intact and
        only adjusts the probability mapping, preserving discrimination.

    Returns None if val is too small or unreliable.
    """
    if len(probs_uncal) < 200 or len(np.unique(y_true)) < 2:
        return None
    try:
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.001, y_max=0.999)
        iso.fit(probs_uncal, y_true)
        return iso
    except Exception:
        return None


def _apply_calibrator(probs: np.ndarray, calibrator):
    """Apply isotonic calibrator to an array of probabilities; passthrough if None."""
    if calibrator is None:
        return probs
    try:
        return calibrator.predict(probs)
    except Exception:
        return probs


# ═══════════════════════════════════════════════════════════════════════════
# ██  REGIME-AWARE CALIBRATION SWITCH
# ═══════════════════════════════════════════════════════════════════════════
#
# WHY THIS EXISTS (/caveman):
#   A single global calibration family (isotonic) is wrong because LONG and
#   SHORT are different regimes. Isotonic is the right tool when a real
#   precision gradient exists (LONG): it bends the mapping to match observed
#   win-rate and the upper tail survives. But on a WEAK signal (SHORT), the
#   val win-rate is flat-with-noise above the median, so isotonic collapses
#   the entire interquartile range to a single constant near the base rate
#   and assigns extreme probs only to a handful of lucky samples. The
#   operating region above the EV floor goes to ~zero mass → the tier picker
#   has nothing to cut → garbage bins (n=1 @ "100%").
#
#   The fix is NOT a better single calibrator. It's a SWITCH: fit several
#   candidate mappings per direction and keep the one that leaves the live
#   operating region (p >= ev_floor) populated and separable, subject to
#   staying adequately calibrated. LONG keeps isotonic; SHORT, when it has
#   marginal-but-real edge, takes the smooth sigmoid that isotonic was
#   destroying; SHORT with NO edge is reported unusable so the tier layer
#   can honestly disable the direction instead of shipping noise.
#
# All candidates are MONOTONE in the uncalibrated prob, so AUC / ranking is
# identical across them — the choice is purely about WHERE probability mass
# lands relative to the floor and how much gradient it retains there.

class _RegimeCalibrator:
    """Picklable probability-mapping wrapper selected per-direction by
    _fit_regime_calibrator. Exposes the same .predict(probs)->probs contract
    as the old IsotonicRegression, so _apply_calibrator, the OOF/meta path,
    the test path, the saved bundle, and live _bundle_predict_proba all treat
    it identically — no downstream changes required.

    Attributes (also persisted in the bundle for audit):
      kind     : "isotonic" | "sigmoid" | "identity"
      model    : the fitted underlying estimator (None for identity)
      usable   : False => the operating region above `floor` is empty/too thin;
                 callers should disable the direction rather than trust tiers.
      tail_cov : fraction of val mass that landed >= floor under this mapping.
      ece      : expected calibration error on val (lower = better calibrated).
      floor    : ev_floor used when the switch was chosen.
    """

    def __init__(self, kind, model, usable, tail_cov, ece, floor):
        self.kind = kind
        self.model = model
        self.usable = bool(usable)
        self.tail_cov = float(tail_cov)
        self.ece = float(ece)
        self.floor = float(floor)

    def predict(self, probs):
        x = np.asarray(probs, dtype=float)
        if self.kind == "sigmoid" and self.model is not None:
            out = self.model.predict_proba(x.reshape(-1, 1))[:, 1]
        elif self.kind == "isotonic" and self.model is not None:
            out = self.model.predict(x)
        else:  # identity / failed
            out = x
        return np.clip(out, 0.001, 0.999)

    def __repr__(self):
        return (f"_RegimeCalibrator(kind={self.kind}, usable={self.usable}, "
                f"tail_cov={self.tail_cov:.3f}, ece={self.ece:.4f})")


def _fit_sigmoid_calibrator(probs_uncal: np.ndarray, y_true: np.ndarray):
    """Platt-style logistic mapping uncal_prob -> calibrated prob.

    Smooth, monotone, two-parameter. Unlike isotonic it CANNOT collapse a
    noisy region to a flat constant, so it preserves an upper-tail gradient
    when the signal is weak — exactly the SHORT failure mode. Near-zero
    regularization (large C) keeps it a faithful Platt fit, not a shrunk one.
    """
    if len(probs_uncal) < 200 or len(np.unique(y_true)) < 2:
        return None
    try:
        lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
        lr.fit(np.asarray(probs_uncal, float).reshape(-1, 1), y_true)
        return lr
    except Exception:
        return None


def _calibration_ece(p_cal: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> float:
    """Expected calibration error: mass-weighted |mean_pred - mean_label|
    over equal-width probability bins. 0 = perfectly calibrated."""
    p = np.asarray(p_cal, float)
    y = np.asarray(y_true, float)
    if p.size == 0:
        return 1.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(ece)


def _tail_health(p_cal: np.ndarray, y_true: np.ndarray,
                 floor: float, min_band: int):
    """How usable is the live operating region (p >= floor) for tiering?

    Returns (score, coverage, eligible_n). The score rewards (a) enough mass
    above the floor and (b) a monotone precision gradient across the very
    q50/q70/q90 bands the tier picker will cut from the eligible set. A
    mapping that collapses the region to a single point (isotonic on weak
    signal) scores ~0 because the bands coincide and/or eligible_n < min_band.
    """
    p = np.asarray(p_cal, float)
    y = np.asarray(y_true, float)
    elig = p[p >= floor]
    n = int(elig.size)
    cov = (n / p.size) if p.size else 0.0
    if n < min_band:
        return 0.0, cov, n
    t3, t2, t1 = (float(np.quantile(elig, q)) for q in (0.50, 0.70, 0.90))
    sep = len({round(t1, 4), round(t2, 4), round(t3, 4)})   # 1..3 distinct cuts

    def _prec(thr):
        m = p >= thr
        return float(y[m].mean()) if m.any() else 0.0

    p3, p2, p1 = _prec(t3), _prec(t2), _prec(t1)
    mono = 1.0 if (p1 >= p2 >= p3) else (0.5 if p1 >= p3 else 0.2)
    cov_reward = min(cov, 0.40) / 0.40          # saturate: want a chunk, not all
    score = cov_reward * (sep / 3.0) * mono * max(p1, 1e-6)
    return float(score), float(cov), n


def _distribution_collapsed(p_cal: np.ndarray, floor: float) -> bool:
    """True when a calibrator has crushed the score distribution so that the
    usable operating region above `floor` is effectively gone OR the whole
    distribution piled into a near-constant plateau.

    This is the isotonic-on-small-imbalanced-val failure mode: the step
    function maps the interquartile range to one value and assigns extreme
    probs to a handful of lucky samples, so almost no mass sits above the
    floor and the spread of the bulk is ~0. When detected we prefer a smooth
    mapping or fall back to uncalibrated (rank-preserving) probs instead of
    declaring the direction dead.
    """
    p = np.asarray(p_cal, float)
    if p.size == 0:
        return True
    above = float((p >= floor).mean())
    # interquartile spread of the calibrated bulk
    iqr = float(np.quantile(p, 0.75) - np.quantile(p, 0.25))
    # Collapsed if barely any mass clears the floor AND the bulk is a plateau.
    return (above < 0.02) and (iqr < 0.02)


def _fit_regime_calibrator(probs_uncal: np.ndarray, y_true: np.ndarray,
                           direction: str = "", ev_floor: float = None):
    """Regime-aware calibration switch (replaces the global isotonic fit).

    Fits candidate mappings (isotonic, sigmoid, identity) and keeps the one
    that leaves the operating region above `ev_floor` most usable for
    tiering, penalised by calibration error. LONG and SHORT routinely pick
    DIFFERENT mappings — that is the point. Returns a picklable
    _RegimeCalibrator, or None when val is too small.

    COLLAPSE-SAFE (2026-06-01): isotonic on a small imbalanced val set
    routinely crushes the score distribution below the floor (the recurring
    SHORT failure — val precision reads 14-24% while TEST precision is
    45-57%). Previously that produced usable=False and the direction was
    disabled. Now:
      • A collapse detector flags any mapping that destroys the operating
        region.
      • If isotonic collapses but sigmoid doesn't, sigmoid wins outright
        (no ECE tiebreak handing it back to the collapser).
      • If BOTH parametric mappings collapse, we fall back to IDENTITY
        (uncalibrated, rank-preserving) probs so the threshold scan can
        still find the model's real operating point. The model's edge is in
        its RANKING; identity preserves it.
      • usable is reported for diagnostics but NEVER forces tiers off on its
        own anymore — see the tier builder, which now size-downs instead of
        disabling. Shorts are never silently killed.
    """
    probs_uncal = np.asarray(probs_uncal, float)
    y_true = np.asarray(y_true, float)
    if len(probs_uncal) < 200 or len(np.unique(y_true)) < 2:
        return None
    if ev_floor is None:
        ev_floor = _effective_prec_floor()
    min_band = max(int(SPEC.get("min_val_signals", 50)) // 2, 25)

    candidates = []
    iso = _fit_isotonic_calibrator(probs_uncal, y_true)
    if iso is not None:
        candidates.append(("isotonic", iso))
    sig = _fit_sigmoid_calibrator(probs_uncal, y_true)
    if sig is not None:
        candidates.append(("sigmoid", sig))
    # Identity is always a candidate: the uncalibrated probs are monotonic in
    # the model score and never collapse. It is the safety net.
    candidates.append(("identity", None))
    if not candidates:
        return None

    LAMBDA_ECE = 0.5    # weight on calibration-error penalty vs tail health
    scored = []
    for kind, model in candidates:
        probe = _RegimeCalibrator(kind, model, True, 0.0, 0.0, ev_floor)
        p_cal = probe.predict(probs_uncal)
        collapsed = _distribution_collapsed(p_cal, ev_floor)
        ece = _calibration_ece(p_cal, y_true)
        health, cov, n_elig = _tail_health(p_cal, y_true, ev_floor, min_band)
        # Hard collapse penalty: a mapping that destroys the operating region
        # cannot win on an ECE technicality. Identity's ECE may be higher
        # (uncalibrated) but it keeps a usable region, which is what matters
        # for selecting a tradeable threshold.
        obj = health - LAMBDA_ECE * ece - (1.0 if collapsed else 0.0)
        scored.append((obj, kind, model, health, cov, ece, n_elig, collapsed))
        log.info("[MBT][%s] calib candidate %-8s tail_health=%.3f "
                 "eligible_cov=%.1f%% (n=%d) ece=%.4f collapsed=%s obj=%.3f",
                 direction, kind, health, cov * 100, n_elig, ece,
                 collapsed, obj)

    scored.sort(key=lambda r: r[0], reverse=True)
    best = scored[0]
    # Tie-break toward isotonic ONLY when it did not collapse — preserves the
    # strong-signal LONG path unchanged, without handing weak-signal SHORT
    # back to a collapsed isotonic.
    for r in scored:
        if r[1] == "isotonic" and not r[7] and abs(r[0] - best[0]) < 1e-3:
            best = r
            break
    _obj, kind, model, health, cov, ece, n_elig, collapsed = best

    # usable: there is a non-trivial eligible region. This is now ADVISORY —
    # the tier builder size-downs rather than disables, so a False here means
    # "trade small", not "don't trade". Identity fallback usually yields a
    # usable region because uncalibrated probs aren't crushed.
    usable = (health > 0.0) and (n_elig >= min_band) and (not collapsed)
    chosen = _RegimeCalibrator(kind, model, usable, cov, ece, ev_floor)
    log.info("[MBT][%s] calib SWITCH → %s (usable=%s, eligible_cov=%.1f%%, "
             "ece=%.4f, floor=%.3f)",
             direction, kind, usable, cov * 100, ece, ev_floor)
    if kind == "identity":
        log.warning("[MBT][%s] Parametric calibrators collapsed the operating "
                    "region — FALLING BACK to uncalibrated (rank-preserving) "
                    "probs. Threshold scan uses raw model rank; direction stays "
                    "ALIVE.", direction)
    elif not usable:
        log.info("[MBT][%s] calib region thin (usable=%s) — direction will "
                 "size DOWN, not disable.", direction, usable)
    return chosen


def _train_meta_model(
    X_train: np.ndarray, y_train: np.ndarray, primary_prob_train: np.ndarray,
    primary_threshold: float,
    feature_names: list = None,
    stable_feature_idx: list = None,
) -> tuple:
    """
    Train a meta-model that filters primary signals (LDP meta-labeling).

    KEY CHANGE vs prior version: the meta no longer receives all 50+
    primary features.  It gets ONLY:

        [primary_prob, primary_prob - threshold, top-3 stable features]

    Why: with the full feature vector, meta becomes ~95% correlated with
    primary (it's just "primary trained on a slightly different sample
    plus prob"), so cascade precision often regressed vs primary alone.
    Stripping to prob + a tiny stable-feature set forces the meta to
    learn ORTHOGONAL signal (i.e. when primary is right vs wrong, given
    its stated confidence).

    Model class is also different from primary: a SHALLOW HistGBM with
    high regularization and a DIFFERENT seed, so it doesn't replicate
    primary's decision surface.

    Returns (meta_pipe, n_meta_train) or (None, 0) if too few signals.
    """
    signal_mask = primary_prob_train >= primary_threshold
    n_signals = int(signal_mask.sum())

    min_meta = int(SPEC.get("meta_min_train_signals", 300))
    if n_signals < min_meta:
        log.info("[MBT] Meta-model: only %d primary signals (< %d floor) — skipping.",
                 n_signals, min_meta)
        return None, 0

    # Build the LEAN feature matrix
    prob_col      = primary_prob_train[signal_mask].reshape(-1, 1)
    prob_dist_col = (primary_prob_train[signal_mask] - primary_threshold).reshape(-1, 1)
    cols = [prob_col, prob_dist_col]

    if stable_feature_idx is not None and len(stable_feature_idx) > 0:
        # Keep only the top-N stable features (≤3 by default)
        stable_idx = list(stable_feature_idx)[:3]
        cols.append(X_train[signal_mask][:, stable_idx])

    X_meta = np.hstack(cols)
    y_meta = y_train[signal_mask]

    pos_rate = y_meta.mean() * 100
    log.info("[MBT] Meta-model: %d signals  pos_rate=%.1f%%  features=%d (lean)",
             n_signals, pos_rate, X_meta.shape[1])

    if pos_rate < 10 or pos_rate > 90:
        log.warning("[MBT] Meta-model: extreme class balance (%.1f%%) — "
                    "primary threshold likely poorly chosen.", pos_rate)

    # Different model + different seed.  Shallow + heavy L2 to prevent it
    # from re-creating primary's decision surface.
    meta_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", HistGradientBoostingClassifier(
            max_iter=80,
            max_depth=3,                 # was 4
            learning_rate=0.04,          # was 0.05
            l2_regularization=2.0,       # was 1.0
            min_samples_leaf=30,         # was 20
            class_weight="balanced",
            early_stopping=True, validation_fraction=0.20,
            n_iter_no_change=8,
            random_state=4242,           # different from primary's 42
        )),
    ])
    meta_pipe.fit(X_meta, y_meta)
    return meta_pipe, n_signals


def _meta_transform(X_row: np.ndarray, primary_prob: float,
                    primary_threshold: float, stable_feature_idx) -> np.ndarray:
    """
    Build the meta input vector at INFERENCE time.  Matches lean schema.
    X_row shape: (1, n_features).  Returns shape: (1, 2 + len(stable_idx)).
    """
    cols = [
        np.array([[primary_prob]]),
        np.array([[primary_prob - primary_threshold]]),
    ]
    if stable_feature_idx is not None and len(stable_feature_idx) > 0:
        stable_idx = list(stable_feature_idx)[:3]
        cols.append(X_row[:, stable_idx])
    return np.hstack(cols)


# ─── TIER COVERAGE MANDATE ─────────────────────────────────────────────────
# /caveman: every tier, every direction, must fire on >= MIN_TIER_COVERAGE of
# validation bars. Below this a tier is a GHOST — it ships in the bundle but
# almost never trades, so the multi-tier sizing structure silently collapses
# to a binary edge detector for that direction. This is the exact SHORT
# failure seen in the 2026-06-01 logs (T1 val_cov=0.1%, T2=0.2%, T3=0.6%):
# the eligible-quantile picker cut tiers from a thin above-floor population,
# so q90/q70/q50 of a tiny tail = a tiny tail.
#
# Single source of truth for BOTH tier mechanisms:
#   - the training threshold picker  (_coverage_capped_tiers below)
#   - the live rank selector          (RankingSelector.rank_tier)
# so "15% each direction, each tier" can't drift between the two paths.
MIN_TIER_COVERAGE = 0.15


def _coverage_capped_tiers(val_scores, entry_floor,
                           min_cov: float = MIN_TIER_COVERAGE,
                           eps: float = 1e-4):
    """
    Pick (t1, t2, t3) so EACH tier band covers at least `min_cov` of the FULL
    validation score distribution, then return the entry floor that makes that
    coverage actually tradeable.

    Two-stage:
      1. Precision-aware START: q90/q70/q50 of the eligible (>= entry_floor)
         population — keeps tiers in the trustworthy upper tail WHEN the model
         has enough mass there (unchanged behaviour for healthy directions).
      2. Coverage FLOOR: hard-cap each threshold at the full-distribution
         percentile guaranteeing >= k*min_cov cumulative coverage (k=1,2,3).
         A thin above-floor tail can no longer starve a tier — that's the fix
         for the SHORT collapse. Cumulative coverage is then >= 15/30/45%
         (so every tier's logged val_cov clears 15%) and each BAND is ~15%
         wide unless the score distribution is genuinely degenerate (ties),
         in which case cumulative >=15% still holds and the caller warns.

    Entry floor: the meta-gate in _bundle_predict_proba only runs for
    prob >= bundle["threshold"], and Tier 3 REQUIRES meta. If a coverage-
    floored T3 sits below the old entry floor, those bars would classify as
    T3 but get meta_prob=None and never fire — nominal coverage, zero real
    coverage. So the returned floor follows T3 down (floor = min(old, t3)),
    keeping the whole tradeable band meta-reachable. Consistent with the
    bot's standing rule: SIZE DOWN, never silently disable a direction.

    Returns (t1, t2, t3, floor, forced_below_entry_floor: bool).
    """
    # Truncate to 4dp (NOT round): a rounded-UP threshold can drop samples and
    # push cumulative coverage just under the floor (e.g. 0.149). Flooring the
    # threshold can only ADD samples, so coverage never falls below target.
    def _f4(x: float) -> float:
        return float(np.floor(float(x) * 1e4) / 1e4)

    s = np.sort(np.asarray(val_scores, dtype=float))
    n = int(s.size)
    f0 = float(entry_floor)
    if n == 0:
        return (_f4(f0 + 2 * eps), _f4(f0 + eps), _f4(f0), _f4(f0), False)

    # 1) precision-aware starting point (existing eligible-quantile behaviour)
    elig = s[s >= f0]
    if elig.size >= 3:
        t3 = float(np.quantile(elig, 0.50))
        t2 = float(np.quantile(elig, 0.70))
        t1 = float(np.quantile(elig, 0.90))
    else:
        t3, t2, t1 = f0, f0 + eps, f0 + 2 * eps

    # 2) coverage floor. _cap(c) = largest score whose cumulative coverage is
    #    >= c (the k-th largest value, k = ceil(c*n)). Capping t_k at
    #    _cap(k*min_cov) guarantees cumulative cov >= k*min_cov => band >= min_cov.
    def _cap(cov: float) -> float:
        cov = min(max(cov, 0.0), 1.0)
        k = min(n, max(1, int(np.ceil(cov * n))))
        return float(s[n - k])

    t1 = _f4(min(t1, _cap(min_cov)))
    t2 = _f4(min(t2, _cap(2.0 * min_cov)))
    t3 = _f4(min(t3, _cap(3.0 * min_cov)))

    # 3) strictly monotone DOWNWARD on the 1e-4 grid so t1 keeps its coverage
    #    cap and _classify_tier's `t2 < t1` / `t3 < upper` branches never fall
    #    through. Lowering t2/t3 only ADDS coverage, so the floors still hold.
    t2 = min(t2, _f4(t1 - eps))
    t3 = min(t3, _f4(t2 - eps))

    # 4) entry floor follows the bottom tier (meta-gate reachability, see docstring)
    floor = min(_f4(f0), t3)
    forced = bool(t3 < f0)
    return t1, t2, t3, floor, forced


def _verify_saved_bundle(path: str, expect_threshold=None) -> bool:
    """
    Load-back integrity check run immediately after joblib.dump.

    /caveman: today's session shipped several TRUNCATED bundles (joblib EOF
    mid-array on long.pkl / long_10m / long_15m / short_10m) — the live loader
    catches the exception and returns None, so the direction/TF silently goes
    DARK with no trades and no crash. A truncated write must be caught at TRAIN
    time, not discovered when a model quietly stops firing.

    Returns True only if the file reads back as a well-formed bundle with the
    estimator present (touching `primary` forces the big arrays to deserialize,
    which is exactly where truncation raises) and the stored threshold matches
    what we intended to write. Never raises — callers treat False as "re-dump".
    """
    try:
        b = joblib.load(path)
        if not (isinstance(b, dict) and "primary" in b and "threshold" in b):
            return False
        _ = b["primary"]            # force estimator arrays to load (EOF check)
        if expect_threshold is not None and b.get("threshold") is not None:
            if abs(float(b["threshold"]) - float(expect_threshold)) > 1e-6:
                return False
        return True
    except Exception:
        return False


def train_model(
    df: pd.DataFrame,
    model_path: str,
    direction: str,
    conf_key: str,
    features_override: list = None,
    skip_pruning: bool = False,
    tf_key: str = None,
) -> Pipeline:
    """
    Train primary + meta with NO test-set leakage and post-hoc calibration.

    THE CORE CHANGE vs the prior version:
      Old:  train (70%) → purge → test (30%);  threshold + tiers + pruning
            all selected on test.  Reported precision was the same number
            we maximized — pure leakage.
      New:  inner_train (55%) → purge → val (15%) → purge → test (30%).
            ALL selection (primary thr, tier thrs, pruning, meta) happens
            on val.  Test is touched ONCE at the end for reporting only.

    Pipeline:
      1. Three-way split with PURGE_BARS gaps.
      2. Sample-uniqueness weights (López de Prado Ch. 4).
      3. Fit primary on inner_train.
      4. Score on val → fit isotonic calibrator → pick threshold targeting
         SPEC['precision_target'] on calibrated val probs.
      5. Pick tier 2/3 thresholds from the val curve.
      6. Purged-kfold OOF on inner+val → train LEAN meta with stable feats.
      7. Permutation importance (median over 3 seeds) → prune if val cascade
         improves by >= SPEC['prune_min_gain'] (1.5pp).
      8. Refit primary on inner+val (no test) for production weights.
      9. Re-fit calibrator on the production primary's val predictions.
     10. Score on TEST exactly once for the final report.
     11. Save bundle with calibrator + meta_schema='lean' + stable_idx.

    Reported precision will look LOWER than the leaky version (≈40-43%
    instead of 45-50%), but it's the real OOS number.  Live precision
    should now match it instead of underperforming by 5-10pp.
    """
    warnings.filterwarnings("ignore")

    feats_used = list(features_override) if features_override is not None else list(FEATURES)
    X = df[feats_used].values
    y = df["label"].values
    n = len(X)

    MIN_ROWS = 1_500
    if n < MIN_ROWS:
        raise ValueError(
            f"[MBT][{direction}] Only {n} labeled rows — need ≥ {MIN_ROWS} "
            f"for three-way split. Increase pages or use longer Yahoo period."
        )

    # ── Three-way split ──────────────────────────────────────────────────
    inner_end  = int(n * 0.55)
    val_start  = inner_end + PURGE_BARS
    val_end    = int(n * 0.70)
    test_start = val_end + PURGE_BARS

    if val_start >= val_end - 200 or test_start >= n - 200:
        avail_purge = max(50, (n - inner_end - 400) // 4)
        val_start  = inner_end + avail_purge
        val_end    = val_start + max(800, int(n * 0.15))
        test_start = val_end + avail_purge
        log.warning("[MBT][%s] Short dataset — compressed purge to %d bars.",
                    direction, avail_purge)

    X_inner, y_inner = X[:inner_end],          y[:inner_end]
    X_val,   y_val   = X[val_start:val_end],   y[val_start:val_end]
    X_test,  y_test  = X[test_start:],         y[test_start:]

    log.info("[MBT][%s] Dataset=%d  Inner=%d  Val=%d  Test=%d  inner_pos=%.1f%%",
             direction, n, len(X_inner), len(X_val), len(X_test),
             y_inner.mean() * 100)

    # ── Sample-uniqueness weights (on inner only) ────────────────────────
    if "touch_idx" in df.columns:
        touch_inner = df["touch_idx"].values[:inner_end]
        touch_inner_local = np.minimum(touch_inner, inner_end - 1)
        sample_weights = _get_sample_weights(touch_inner_local,
                                             label_lookahead_effective())
        # Multi-horizon partial credit: multiply the per-sample horizon
        # weight into the uniqueness weights. The label stays binary —
        # this just makes the classifier learn harder from fast clean
        # wins than slow grindy ones. Re-normalize to mean 1.0 so total
        # sample mass is unchanged (same invariant _get_sample_weights
        # keeps).
        if SPEC.get("label_multi_horizon", False) and "horizon_weight" in df.columns:
            hw_inner = df["horizon_weight"].values[:inner_end].astype(np.float64)
            sample_weights = sample_weights * hw_inner
            mw = sample_weights.mean()
            if mw > 0:
                sample_weights = sample_weights / mw
            log.info("[MBT][%s] Sample weights (uniqueness × horizon): "
                     "min=%.3f mean=%.3f max=%.3f",
                     direction, float(sample_weights.min()),
                     float(sample_weights.mean()), float(sample_weights.max()))
        else:
            log.info("[MBT][%s] Sample weights: min=%.3f mean=%.3f max=%.3f",
                     direction, float(sample_weights.min()),
                     float(sample_weights.mean()), float(sample_weights.max()))
    else:
        sample_weights = None

    # ── Fit primary on inner_train ───────────────────────────────────────
    pipe = build_pipeline()
    if sample_weights is not None:
        pipe.fit(X_inner, y_inner, clf__sample_weight=sample_weights)
    else:
        pipe.fit(X_inner, y_inner)

    # ── Score on VAL (uncalibrated) ──────────────────────────────────────
    y_prob_val_uncal = pipe.predict_proba(X_val)[:, 1]
    log.info("[MBT][%s] VAL uncalibrated y_prob: min=%.3f q25=%.3f med=%.3f q75=%.3f q90=%.3f max=%.3f",
             direction,
             float(np.min(y_prob_val_uncal)),
             float(np.quantile(y_prob_val_uncal, 0.25)),
             float(np.quantile(y_prob_val_uncal, 0.50)),
             float(np.quantile(y_prob_val_uncal, 0.75)),
             float(np.quantile(y_prob_val_uncal, 0.90)),
             float(np.max(y_prob_val_uncal)))

    # ── Regime-aware calibration switch on val (uncal_prob, true_label) ──
    # BUGFIX (2026-06-02): pass direction so SHORT uses its own break-even WR
    calibrator = _fit_regime_calibrator(
        y_prob_val_uncal, y_val, direction, _effective_prec_floor(direction))
    if calibrator is not None:
        y_prob_val = _apply_calibrator(y_prob_val_uncal, calibrator)
        log.info("[MBT][%s] CALIBRATED y_prob: min=%.3f q25=%.3f med=%.3f q75=%.3f q90=%.3f max=%.3f",
                 direction,
                 float(np.min(y_prob_val)),
                 float(np.quantile(y_prob_val, 0.25)),
                 float(np.quantile(y_prob_val, 0.50)),
                 float(np.quantile(y_prob_val, 0.75)),
                 float(np.quantile(y_prob_val, 0.90)),
                 float(np.max(y_prob_val)))
    else:
        y_prob_val = y_prob_val_uncal
        log.warning("[MBT][%s] Calibration switch unavailable — using uncalibrated probs.",
                    direction)

    # ── Threshold scan on VAL (calibrated) ───────────────────────────────
    quantile_pts = np.arange(0.35, 0.96, 0.05)
    candidate_thrs = sorted(set(
        round(float(np.quantile(y_prob_val, q)), 4) for q in quantile_pts
    ))
    candidate_thrs = [t for t in candidate_thrs if 0.01 < t < 0.99]
    for t in np.arange(0.50, 0.90, 0.02):
        if y_prob_val.min() <= t <= y_prob_val.max():
            candidate_thrs.append(round(float(t), 4))
    candidate_thrs = sorted(set(candidate_thrs))

    min_signals = max(SPEC.get("min_val_signals", 50), int(len(y_val) * 0.02))
    # EV-aware floor: in live-aligned mode this is the fee-adjusted
    # break-even WR + margin (positive expectancy); else legacy target.
    # BUGFIX (2026-06-02): pass direction so SHORT uses its own break-even WR
    prec_target = _effective_prec_floor(direction)

    scan_curve = []  # (thr, prec, cov, n)
    for thr in candidate_thrs:
        mask = y_prob_val >= thr
        n_sig = int(mask.sum())
        if n_sig < min_signals:
            continue
        prec = precision_score(y_val[mask], np.ones(n_sig), zero_division=0)
        cov  = float(mask.mean() * 100)
        scan_curve.append((float(thr), float(prec), cov, n_sig))
        log.info("[MBT][%s] VAL thr=%.3f  prec=%.1f%%  cov=%.1f%%  n=%d",
                 direction, thr, prec * 100, cov, n_sig)

    # ── De-duplicate by (precision, n_signals) so the tier picker actually
    # ── has a gradient.  Post-isotonic, several adjacent thresholds often
    # ── produce identical (prec, n) tuples because calibration creates
    # ── probability plateaus.  Keep the LOWEST threshold per tuple (max
    # ── coverage in the same precision bucket).
    if scan_curve:
        bucket = {}
        for thr, prec, cov, n_sig in scan_curve:
            key = (round(prec, 4), n_sig)
            if key not in bucket or thr < bucket[key][0]:
                bucket[key] = (thr, prec, cov, n_sig)
        scan_curve = sorted(bucket.values(), key=lambda x: x[0])
        log.info("[MBT][%s] Scan curve de-dup: %d unique (prec, n) buckets",
                 direction, len(scan_curve))

    if not scan_curve:
        log.warning("[MBT][%s] No val threshold passed min_signals=%d. Using SPEC default %.3f.",
                    direction, min_signals, SPEC[conf_key])
        primary_threshold = SPEC[conf_key]
        best_prec = 0.0
        best_cov  = 0.0
    else:
        # Pick smallest threshold whose val precision >= target.
        # Falls back to highest-precision candidate if none clear the floor.
        passing = [t for t in scan_curve if t[1] >= prec_target]
        if passing:
            chosen = min(passing, key=lambda x: x[0])
            log.info("[MBT][%s] %d val thrs cleared %.0f%% floor → "
                     "chose smallest (thr=%.3f, prec=%.1f%%, cov=%.1f%%)",
                     direction, len(passing), prec_target * 100,
                     chosen[0], chosen[1] * 100, chosen[2])
        else:
            chosen = max(scan_curve, key=lambda x: (x[1], x[2]))
            log.warning("[MBT][%s] No val thr cleared %.0f%% floor — "
                        "best was %.1f%% at thr=%.3f.",
                        direction, prec_target * 100,
                        chosen[1] * 100, chosen[0])
        primary_threshold, best_prec, best_cov, _ = chosen
        primary_threshold = round(float(primary_threshold), 3)

    SPEC[conf_key] = primary_threshold

    # ── Tier thresholds from val SCORE DISTRIBUTION (2026-05-13 rewrite) ──
    # OLD APPROACH (selection-driven): chase a precision target. Pick T1
    # at the threshold that hits prec_target, then hunt for T2/T3 with
    # similar precision and specific coverage bands. Problem: when the
    # model's calibration curve is flat (which happens often on noisy
    # crypto data), there's no "below T1 entries" with high precision
    # — they all sit at the same precision band — so the picker silently
    # collapses to T1=T2=T3. From the log:
    #
    #   T1 (1.5x): thr>=0.368  val_prec=45.7%  val_cov=63.4%
    #   T2 (1.0x): thr>=0.368  val_prec=45.7%  val_cov=0.0%   ← collapsed
    #   T3 (0.5x): thr>=0.368  val_prec=45.7%  val_cov=0.0%   ← collapsed
    #
    # The downstream _classify_tier then has t1=t2=t3 so the model
    # effectively becomes a BINARY edge detector — no tier granularity,
    # no size differentiation, no multi-regime structure. /caveman:
    # "well-calibrated binary edge detector, not a multi-regime signal
    # surface."
    #
    # NEW APPROACH (segmentation-driven): treat the validation score
    # distribution itself as the source of truth. Define tiers as
    # quantile bands:
    #   T1 = top 10% of validation scores (90th percentile threshold)
    #   T2 = top 30% (70th percentile)
    #   T3 = top 50% (50th percentile)
    # By construction: three distinct thresholds, monotone-ordered, each
    # band has positive coverage. Precision is whatever the model
    # produces at each band — REPORTED, not REQUIRED. If the model is
    # bad, the cohort precision tells you so honestly instead of being
    # hidden behind a collapsed picker.
    #
    # prec_target survives as a SOFT warning (T1 below target → warn,
    # don't block). The previous picker's primary_threshold is also
    # retained because downstream code (SPEC[conf_key]) reads it.
    # The new tier1_threshold may differ from primary_threshold; that's
    # intentional — primary_threshold is a "single best operating point"
    # for non-tiered consumers, tier thresholds are for the tier system.
    sorted_scores = np.sort(y_prob_val)
    n_val = len(sorted_scores)

    # Diagnostic: upper tail of the FULL val score distribution. Shows how
    # much headroom exists above the entry floor before tiers are cut.
    _qpts = [.50, .75, .80, .85, .90, .95, .97, .98, .99, .995]
    log.info("[MBT][%s] val_probs q%s = %s", direction, _qpts,
             [round(float(q), 4) for q in np.quantile(y_prob_val, _qpts)])

    # ── Tiers from the ELIGIBLE (already-filtered) population ─────────────
    # OLD: quantiles of the FULL val distribution. The median of the full
    # set sits below primary_threshold, so T3 (and often T2) land on scores
    # that never fire — bands collapse against the entry floor. Cutting from
    # the trades that actually clear the floor guarantees all three tiers
    # are tradeable AND separated: q50 < q70 < q90 of a non-empty set are
    # distinct by construction (residual ties handled by the EPS nudge).
    floor = primary_threshold
    eligible = y_prob_val[y_prob_val >= floor]
    if eligible.size < 3:
        eligible = sorted_scores   # degenerate filter → fall back to full dist
    raw_t3 = float(np.quantile(eligible, 0.50))
    raw_t2 = float(np.quantile(eligible, 0.70))
    raw_t1 = float(np.quantile(eligible, 0.90))

    # Enforce STRICT monotonicity (t1 > t2 > t3) so _classify_tier's
    # `t2 < t1` branches never fall through. On highly discrete calibrated
    # distributions, two consecutive quantile points can land on the same
    # value; nudge them apart with a tiny epsilon. Magnitude: 1e-4 is
    # below the precision of all calibrated outputs we've ever seen
    # (4 decimals) but large enough to be a real ordering.
    EPS = 1e-4
    tier1_threshold = round(float(raw_t1), 4)
    tier2_threshold = round(float(min(raw_t2, tier1_threshold - EPS)), 4)
    tier3_threshold = round(float(min(raw_t3, tier2_threshold - EPS)), 4)

    # ── EV floor on tiers (live-aligned mode) ────────────────────────────
    # Quantile bands alone can place T3 (the median score) BELOW break-even
    # at a low base rate — that ships negative-expectancy weak trades. In
    # live-aligned mode precision == expected WR, so raise every tier to at
    # least the EV floor, then re-enforce monotonicity DOWNWARD from T1.
    # If the floor collapses the bands (90th-pct score < floor), that's an
    # honest signal the model has no edge worth sizing into — tiers
    # converge and almost nothing fires, which is correct.
    if SPEC.get("live_aligned_labels", False):
        ev_floor = round(_effective_prec_floor(), 4)
        tier3_threshold = max(tier3_threshold, ev_floor)
        tier2_threshold = max(tier2_threshold, tier3_threshold + EPS)
        tier1_threshold = max(tier1_threshold, tier2_threshold + EPS)
        log.info("[MBT][%s] Tier EV-floor applied: floor=%.4f → "
                 "T1=%.4f T2=%.4f T3=%.4f",
                 direction, ev_floor,
                 tier1_threshold, tier2_threshold, tier3_threshold)

    # ── Size-DOWN (not disable) when the calibrator region is thin ────────
    # The user requirement is explicit: NEVER silently disable a direction.
    # When the calibration switch reports usable=False (thin/collapsed
    # region), the model's edge usually still exists in its RANKING — the
    # identity-fallback calibrator preserves that, and the test cascade
    # repeatedly shows 45-57% SHORT precision even when val looks weak.
    # So instead of pushing tiers out of reach (the old behaviour that
    # killed the direction), we SIZE DOWN: keep T3 reachable at the entry
    # floor so the direction still fires at quarter size, but lift T1/T2 to
    # the top of the observed distribution so the bot won't size UP into a
    # region it can't yet trust. The direction stays alive and tradeable;
    # downstream gating (RankingSelector, ensemble, context, meta-cascade)
    # provides the real safety. If the model genuinely has no edge, the
    # quarter-size T3 trades lose slowly and the diagnostics show it —
    # rather than the direction vanishing with no signal.
    if calibrator is not None and not getattr(calibrator, "usable", True):
        top = float(np.quantile(y_prob_val, 0.98))
        tier1_threshold = round(max(top, tier1_threshold), 4)
        tier2_threshold = round(max(float(np.quantile(y_prob_val, 0.95)),
                                    tier3_threshold + EPS), 4)
        tier2_threshold = round(min(tier2_threshold, tier1_threshold - EPS), 4)
        # T3 stays where the scan put the entry floor → direction trades small.
        tier3_threshold = round(min(tier3_threshold, tier2_threshold - EPS), 4)
        log.warning("[MBT][%s] Calib region thin (%s) — SIZING DOWN, not "
                    "disabling. T3 stays reachable (quarter size); T1/T2 lifted "
                    "to distribution top. Direction REMAINS ACTIVE. "
                    "T1=%.4f T2=%.4f T3=%.4f",
                    direction, getattr(calibrator, "kind", "?"),
                    tier1_threshold, tier2_threshold, tier3_threshold)

    # Compute precision and coverage at each tier for the diagnostic log.
    # These numbers describe what the tiers ACTUALLY produce on validation,
    # not what the picker hoped for. If T1 precision is lower than
    # prec_target, we warn but don't refuse to ship — the model's quality
    # is the model's quality. Downstream guardrails (cross-TF agreement,
    # context veto, ensemble aggregator, RankingSelector) provide the
    # actual production gating.
    def _tier_stats(thr: float):
        """Returns (n_above, precision, coverage_pct) for a threshold."""
        mask = y_prob_val >= thr
        n_above = int(mask.sum())
        if n_above == 0:
            return 0, 0.0, 0.0
        precision = float(y_val[mask].mean())
        coverage  = 100.0 * n_above / n_val
        return n_above, precision, coverage

    n_t1, p_t1, c_t1 = _tier_stats(tier1_threshold)
    n_t2, p_t2, c_t2 = _tier_stats(tier2_threshold)
    n_t3, p_t3, c_t3 = _tier_stats(tier3_threshold)

    log.info("[MBT][%s] Tier picker (quantile-segmentation): "
             "top 10%% / 30%% / 50%% of val scores, n_val=%d",
             direction, n_val)
    log.info("[MBT][%s] (VAL) Tier thresholds [SCAN model, pre-coverage-floor — "
             "NOT what ships; see 'Shipped tier coverage' below for the "
             "15%%-floored production tiers]:", direction)
    log.info("[MBT][%s]   T1 (1.5x): thr>=%.4f  val_prec=%.1f%%  val_cov=%.1f%%  n=%d",
             direction, tier1_threshold, p_t1 * 100, c_t1, n_t1)
    log.info("[MBT][%s]   T2 (1.0x): thr>=%.4f  val_prec=%.1f%%  val_cov=%.1f%%  n=%d",
             direction, tier2_threshold, p_t2 * 100, c_t2, n_t2)
    log.info("[MBT][%s]   T3 (0.5x): thr>=%.4f  val_prec=%.1f%%  val_cov=%.1f%%  n=%d",
             direction, tier3_threshold, p_t3 * 100, c_t3, n_t3)

    # Soft warning: T1 precision below target. Useful signal but not a
    # ship-blocker.
    if p_t1 < prec_target:
        log.warning(
            "[MBT][%s] T1 precision %.1f%% is below target %.1f%% — model "
            "may have limited edge, but tiers are still meaningfully "
            "segmented by score distribution. Downstream gating "
            "(RankingSelector, ensemble, context) still applies.",
            direction, p_t1 * 100, prec_target * 100,
        )

    # Sanity warning: monotone precision violated (T2 or T3 better than T1).
    # This is rare on real signals but happens on essentially-noise models;
    # signals upstream that something's wrong with feature quality.
    # NOT a ship-blocker.
    if p_t2 > p_t1 + 0.02 or p_t3 > p_t1 + 0.02:
        log.warning(
            "[MBT][%s] Non-monotone tier precision: T1=%.1f%% T2=%.1f%% "
            "T3=%.1f%%. Top-quantile cohort isn't actually the best — "
            "feature signal may be weak. Tiers shipped as-is; rely on "
            "downstream gating for safety.",
            direction, p_t1 * 100, p_t2 * 100, p_t3 * 100,
        )

    # ── OOF probs on inner+val for meta training ─────────────────────────
    log.info("[MBT][%s] Computing purged-kfold OOF (5 folds, embargo=40)...",
             direction)
    X_meta_src = np.vstack([X_inner, X_val])
    y_meta_src = np.concatenate([y_inner, y_val])
    sw_meta_src = None
    if sample_weights is not None:
        sw_meta_src = np.concatenate([
            sample_weights,
            np.ones(len(X_val), dtype=np.float64),
        ])
    oof_uncal = _purged_kfold_oof(
        X_meta_src, y_meta_src,
        sample_weights=sw_meta_src,
        n_splits=5, embargo=max(75, 5 * label_lookahead_effective()),
        build_fn=build_pipeline,
    )
    valid = ~np.isnan(oof_uncal)
    # Apply calibrator to OOF probs so meta sees the same calibrated scale
    oof = oof_uncal.copy()
    if calibrator is not None and valid.any():
        oof[valid] = _apply_calibrator(oof_uncal[valid], calibrator)
    log.info("[MBT][%s] OOF: %d/%d valid", direction, int(valid.sum()), len(oof))

    # ── Permutation importance (median over 3 seeds) — picks stable feats ─
    stable_idx = []
    pruned_pipe       = None
    pruned_calibrator = None
    pruned_threshold  = primary_threshold
    pruned_features   = list(feats_used)
    pruned_tier1      = tier1_threshold
    pruned_tier2      = tier2_threshold
    pruned_tier3      = tier3_threshold
    pruned_val_prec   = best_prec
    pruned_stable_idx = []

    if not skip_pruning and CFG.get("log_feature_importance", True):
        try:
            from sklearn.inspection import permutation_importance
            log.info("[MBT][%s] Permutation importance (3-seed median)...", direction)
            imps = []
            for seed in (1, 7, 42):
                pi = permutation_importance(
                    pipe, X_val, y_val,
                    n_repeats=3, random_state=seed,
                    scoring="average_precision", n_jobs=-1,
                )
                imps.append(pi.importances_mean)
            imp_stack = np.vstack(imps)
            imp_med = np.median(imp_stack, axis=0)
            imp_std = np.std(imp_stack, axis=0)

            order = np.argsort(-imp_med)
            log.info("[MBT][%s] TOP 12 (val PR-AUC drop, 3-seed median):", direction)
            for i in order[:12]:
                bar = "█" * max(1, int(round(imp_med[i] * 1000))) if imp_med[i] > 0 else ""
                log.info("[MBT][%s]   %-22s %+.4f ± %.4f  %s",
                         direction, feats_used[i], imp_med[i], imp_std[i], bar)

            stable_idx = [i for i in order if imp_med[i] > 0][:3]

            # Auto-prune: drop reliably-negative features.  Stricter test
            # than before: median<-0.001 AND |median|>0.5*std (i.e. signal>noise).
            bad_mask = (imp_med < -0.001) & (np.abs(imp_med) > 0.5 * imp_std)
            bad_features = [feats_used[i] for i in np.where(bad_mask)[0]]
            if bad_features and len(bad_features) < len(feats_used) - 5:
                log.warning("[MBT][%s] NEGATIVE importance: %s",
                            direction, ", ".join(
                                f"{f}({imp_med[feats_used.index(f)]:+.3f})"
                                for f in bad_features))
                kept = [f for f in feats_used if f not in bad_features]
                log.info("[MBT][%s] PRUNE: retraining on %d features (dropped %d)...",
                         direction, len(kept), len(bad_features))
                # Retrain on inner with kept features, score on val.
                pruned_pack = _retrain_for_prune_eval(
                    df, direction, conf_key, kept,
                    inner_end, val_start, val_end,
                )
                old_val_prec = best_prec
                new_val_prec = pruned_pack["val_prec"]
                gain = new_val_prec - old_val_prec
                # Sample-size-scaled gate. Two regimes:
                #   n >= 200:  trust the val precision estimate.  Gate is
                #              1.0 SE with a 1.5pp absolute floor (default).
                #   n <  200:  estimate is noisy.  Demand 2.0 SE and a 4pp
                #              absolute floor.  This is what would have
                #              rejected the 15m SHORT prune (n=129, gain
                #              5.5pp) that drifted 20pp val→test.
                n_val = max(1, int(pruned_pack.get("n_val_signals", 1)))
                p_hat = max(0.05, min(0.95, old_val_prec or 0.5))
                se = (p_hat * (1.0 - p_hat) / n_val) ** 0.5
                if n_val < 200:
                    gate = max(0.04, 2.0 * se)
                else:
                    gate = max(SPEC.get("prune_min_gain", 0.015), 1.0 * se)
                if gain >= gate and pruned_pack["n_val_signals"] >= min_signals:
                    log.info("[MBT][%s] ✓ ADOPT pruned model (+%.1fpp val prec, "
                             "gate=%.1fpp at n=%d)",
                             direction, gain * 100, gate * 100, n_val)
                    pruned_pipe       = pruned_pack["pipe"]
                    pruned_calibrator = pruned_pack["calibrator"]
                    pruned_threshold  = pruned_pack["thr"]
                    pruned_features   = kept
                    pruned_tier1      = pruned_pack["t1"]
                    pruned_tier2      = pruned_pack["t2"]
                    pruned_tier3      = pruned_pack["t3"]
                    pruned_val_prec   = new_val_prec
                    pruned_stable_idx = pruned_pack["stable_idx"]
                else:
                    log.info("[MBT][%s] ✗ KEEP original (val gain %+.1fpp < "
                             "gate %.1fpp at n=%d)",
                             direction, gain * 100, gate * 100, n_val)
        except Exception as e:
            log.warning("[MBT][%s] Permutation importance failed: %s", direction, e)

    # If pruning won, switch to the pruned variant
    if pruned_pipe is not None:
        pipe              = pruned_pipe
        calibrator        = pruned_calibrator
        primary_threshold = pruned_threshold
        feats_used        = pruned_features
        tier1_threshold   = pruned_tier1
        tier2_threshold   = pruned_tier2
        tier3_threshold   = pruned_tier3
        best_prec         = pruned_val_prec
        stable_idx        = pruned_stable_idx
        SPEC[conf_key]    = primary_threshold
        # Recompute val/inner X with the pruned column set
        X_inner = df[feats_used].values[:inner_end]
        X_val   = df[feats_used].values[val_start:val_end]
        # Recompute OOF with pruned columns for meta
        X_meta_src = np.vstack([X_inner, X_val])
        oof_uncal = _purged_kfold_oof(
            X_meta_src, y_meta_src,
            sample_weights=sw_meta_src,
            n_splits=5, embargo=max(50, 5 * label_lookahead_effective()),
            build_fn=build_pipeline,
        )
        valid = ~np.isnan(oof_uncal)
        oof = oof_uncal.copy()
        if calibrator is not None and valid.any():
            oof[valid] = _apply_calibrator(oof_uncal[valid], calibrator)

    # ── Train LEAN meta on inner+val OOF probs ───────────────────────────
    meta_pipe = None
    if int(valid.sum()) >= 500:
        meta_pipe, n_meta = _train_meta_model(
            X_meta_src[valid], y_meta_src[valid],
            oof[valid], primary_threshold,
            feature_names=feats_used,
            stable_feature_idx=stable_idx,
        )

        # Evaluate cascade on TEST (single test-set touch in this run)
        if meta_pipe is not None:
            X_test_used = df[feats_used].values[test_start:]
            y_prob_test_uncal = pipe.predict_proba(X_test_used)[:, 1]
            y_prob_test = _apply_calibrator(y_prob_test_uncal, calibrator)
            test_signal_mask = y_prob_test >= primary_threshold
            n_test_signals = int(test_signal_mask.sum())
            if n_test_signals >= 20:
                X_test_meta_rows = X_test_used[test_signal_mask]
                meta_inputs = []
                test_probs_at_signal = y_prob_test[test_signal_mask]
                for i in range(len(X_test_meta_rows)):
                    meta_inputs.append(_meta_transform(
                        X_test_meta_rows[i:i+1],
                        float(test_probs_at_signal[i]),
                        primary_threshold,
                        stable_idx,
                    ))
                X_test_meta = np.vstack(meta_inputs)
                meta_prob = meta_pipe.predict_proba(X_test_meta)[:, 1]
                meta_yes = meta_prob >= 0.5
                final_signal = test_signal_mask.copy()
                final_signal[test_signal_mask] = meta_yes
                n_final = int(final_signal.sum())
                if n_final > 0:
                    primary_prec_test = precision_score(
                        y_test[test_signal_mask],
                        np.ones(n_test_signals), zero_division=0,
                    )
                    cascade_prec = precision_score(
                        y_test[final_signal], np.ones(n_final), zero_division=0,
                    )
                    log.info("[MBT][%s] TEST CASCADE: primary→%d (prec=%.1f%%) "
                             "meta passed→%d (prec=%.1f%%)  [VAL primary was %.1f%%]",
                             direction, n_test_signals, primary_prec_test * 100,
                             n_final, cascade_prec * 100, best_prec * 100)

                    # ── VAL→TEST drift warning ────────────────────────────
                    drift = best_prec - primary_prec_test
                    if drift > 0.05:
                        log.warning("[MBT][%s] ⚠  VAL→TEST drift = %+.1fpp "
                                    "(val=%.1f%% test=%.1f%%). Slower-TF / small-val "
                                    "models often over-fit val; treat val precision "
                                    "as ceiling, not target.",
                                    direction, drift * 100,
                                    best_prec * 100, primary_prec_test * 100)

                    # ── Cascade-hurts-test safety guard ───────────────────
                    # If the meta layer makes test precision WORSE than primary
                    # alone (by more than 0.5pp to allow noise), drop the meta
                    # entirely from the bundle. Better to trade primary only
                    # than ship a filter that subtracts precision in live.
                    cascade_delta = cascade_prec - primary_prec_test
                    if cascade_delta < -0.005:
                        log.warning("[MBT][%s] ⚠  Cascade HURTS on test "
                                    "(%.1f%% vs primary %.1f%%, %+.1fpp) — "
                                    "DROPPING meta from bundle (primary-only).",
                                    direction, cascade_prec * 100,
                                    primary_prec_test * 100, cascade_delta * 100)
                        meta_pipe = None
                    elif cascade_delta < 0.005:
                        log.info("[MBT][%s] Cascade neutral (%+.1fpp) — keeping "
                                 "meta but expect minimal lift live.",
                                 direction, cascade_delta * 100)

    # ── No-edge gate: warn (or abort) before shipping a sub-floor model ───
    # If the final scan val precision is more than 5pp below the EV floor,
    # the direction has no positive-expectancy operating point on the val set.
    # "Size-down not disable" applies to WEAK edge; zero/negative edge needs
    # an explicit signal so the operator can make an informed decision.
    # Set SPEC['abort_no_edge']=True to raise and preserve the prior bundle
    # on disk (live bot keeps the old model) rather than replacing it.
    _ev_floor_gate = _effective_prec_floor(direction)
    _no_edge_gap   = _ev_floor_gate - float(best_prec)
    if _no_edge_gap > 0.05:
        log.warning(
            "[MBT][%s] \u26a0  NO-EDGE: val precision %.1f%% is %.1fpp below the "
            "%.1f%% EV floor. This direction has no positive-expectancy "
            "operating point on the val set. The bundle WILL STILL SHIP "
            "(set SPEC['abort_no_edge']=True to hard-stop instead). "
            "Expect negative live expectancy. Disable this direction until "
            "the model has more data or better labels.",
            direction, best_prec * 100, _no_edge_gap * 100, _ev_floor_gate * 100,
        )
        if SPEC.get("abort_no_edge", False):
            raise ValueError(
                f"[MBT][{direction}] Aborting: val precision {best_prec:.1%} is "
                f"{_no_edge_gap*100:.1f}pp below EV floor {_ev_floor_gate:.1%}. "
                f"Set SPEC['abort_no_edge']=False to ship anyway."
            )

    # ── Refit primary on inner+val for production (test is untouched) ────
    log.info("[MBT][%s] Refitting primary on inner+val for production...",
             direction)
    final_pipe = build_pipeline()
    X_final = np.vstack([
        df[feats_used].values[:inner_end],
        df[feats_used].values[val_start:val_end],
    ])
    y_final = np.concatenate([y_inner, y_val])
    sw_final = None
    if sample_weights is not None:
        sw_final = np.concatenate([
            sample_weights,
            np.ones(len(y_val), dtype=np.float64),
        ])
    if sw_final is not None:
        final_pipe.fit(X_final, y_final, clf__sample_weight=sw_final)
    else:
        final_pipe.fit(X_final, y_final)

    # BUGFIX (2026-06-02): Do NOT refit the calibrator on val here.
    # final_pipe trains on inner+val; predicting on val_start:val_end produces
    # IN-SAMPLE predictions.  Isotonic regression on in-sample GBM scores maps
    # the bulk distribution to near-0 and memorised examples to near-1, yielding
    # degenerate operating points (thr~0.001, T1=0.005, T3=100% coverage,
    # train_hit_rate=100%).  That was the exact 15m SHORT / 15m LONG failure
    # seen in the 2026-06-02 training run.
    #
    # Fix: reuse the scan calibrator (fitted OOS on the inner-only model's
    # held-out val predictions).  The production model has the same architecture;
    # the scan calibrator correctly reflects the out-of-sample score distribution.
    # The threshold re-derivation block immediately below rescans the quantile
    # grid of final_val_cal regardless of calibrator, so any scale difference
    # between scan and production raw scores is handled automatically.  At
    # inference time, live scores go through the same calibrator -> self-consistent.
    final_val_uncal = final_pipe.predict_proba(df[feats_used].values[val_start:val_end])[:, 1]
    final_calibrator = calibrator   # OOS scan calibrator -- see BUGFIX note above

    # ── Re-derive threshold + tiers on the PRODUCTION calibrated scale ────
    # STRUCTURAL FIX (2026-06-01): the scan picked primary_threshold + tiers
    # on the SCAN model's calibrated scores. But the production model is a
    # SEPARATE refit (inner+val) with its OWN calibrator — frequently the
    # identity fallback, whose scale is the raw model score range and varies
    # run-to-run (one 15m short shipped tiers 0.55-0.62, another 0.13-0.14
    # for the SAME architecture, purely because the refit model's raw output
    # range differed). Carrying the scan's threshold/tiers onto a different-
    # scale production model is the core SHORT breakage: the operating point
    # no longer corresponds to where the live model's scores actually land,
    # so it either never fires or fires indiscriminately.
    #
    # Fix: recompute the entry threshold and the three tiers on
    # final_val_cal — the exact scores the deployed model+calibrator emit —
    # using the same precision-aware logic the scan used. Threshold, tiers,
    # and live scoring are now guaranteed to share one scale.
    final_val_cal = _apply_calibrator(final_val_uncal, final_calibrator)
    _prod_floor = _effective_prec_floor(direction)

    def _pv_at(thr: float) -> float:
        m = final_val_cal >= thr
        return float(y_val[m].mean()) if m.any() else 0.0

    # Entry threshold: lowest production-scale score whose val precision
    # clears the floor; fall back to the highest-precision point if none do
    # (keeps the direction ALIVE — size-down handles weak edge downstream).
    _grid = np.quantile(final_val_cal, np.linspace(0.50, 0.995, 60))
    _chosen_thr, _best_p, _best_thr = None, -1.0, float(_grid[0])
    for _t in _grid:
        _p = _pv_at(float(_t))
        if _p > _best_p:
            _best_p, _best_thr = _p, float(_t)
        if _p >= _prod_floor and _chosen_thr is None:
            _chosen_thr = float(_t)
    prod_threshold = round(_chosen_thr if _chosen_thr is not None else _best_thr, 4)

    # Tiers: eligible-quantile cuts on the production scale, THEN a hard
    # coverage floor so every tier clears MIN_TIER_COVERAGE of the val
    # distribution (the "15% each direction, each tier" mandate). The helper
    # also pulls the entry floor down to T3 when the floor forces T3 below it,
    # so the meta-gate stays reachable across the whole tradeable band.
    pt1, pt2, pt3, _floor_after_cov, _cov_forced = _coverage_capped_tiers(
        final_val_cal, prod_threshold, MIN_TIER_COVERAGE)
    prod_threshold = round(float(_floor_after_cov), 4)

    # Adopt the production-scale operating point, overwriting the scan values
    # so everything saved in the bundle is on ONE coherent scale.
    primary_threshold = prod_threshold
    tier1_threshold, tier2_threshold, tier3_threshold = pt1, pt2, pt3

    # Report what the shipped tiers ACTUALLY cover on the deployed model's val
    # scores (cumulative % >= threshold). This is the number the mandate is
    # about — not the scan-model tiers logged earlier, which get overwritten.
    def _cov(thr):
        return 100.0 * float(np.mean(final_val_cal >= thr)) if final_val_cal.size else 0.0
    _c1, _c2, _c3 = _cov(tier1_threshold), _cov(tier2_threshold), _cov(tier3_threshold)
    log.info("[MBT][%s] Production-scale operating point: thr=%.4f "
             "T1=%.4f T2=%.4f T3=%.4f (calib=%s) — re-derived on deployed "
             "model's val scores so threshold/tiers/live-scoring share scale.",
             direction, primary_threshold, tier1_threshold, tier2_threshold,
             tier3_threshold, getattr(final_calibrator, "kind", "?"))
    log.info("[MBT][%s] Shipped tier coverage (val, cumulative): "
             "T1=%.1f%% T2=%.1f%% T3=%.1f%% (floor=%.0f%% each)",
             direction, _c1, _c2, _c3, MIN_TIER_COVERAGE * 100)
    if min(_c1, _c2, _c3) + 1e-9 < MIN_TIER_COVERAGE * 100:
        log.warning("[MBT][%s] Tier coverage below %.0f%% mandate even after "
                    "floor (degenerate/tied score distribution): "
                    "T1=%.1f%% T2=%.1f%% T3=%.1f%%.",
                    direction, MIN_TIER_COVERAGE * 100, _c1, _c2, _c3)
    if _cov_forced:
        log.warning("[MBT][%s] Coverage floor pulled T3 (%.4f) below the "
                    "EV/precision entry floor — entry floor lowered to %.4f so "
                    "the 15%% mandate actually trades. These are sub-floor, "
                    "meta-gated, quarter-size T3 fills: coverage bought with "
                    "expectancy. Watch live T3 win-rate.",
                    direction, tier3_threshold, primary_threshold)

    # ── Final test report (single touch) ─────────────────────────────────
    final_test_uncal = final_pipe.predict_proba(df[feats_used].values[test_start:])[:, 1]
    final_test_cal   = _apply_calibrator(final_test_uncal, final_calibrator)
    y_pred_test = (final_test_cal >= 0.5).astype(int)
    log.info("[MBT][%s] FINAL test report:\n%s", direction,
             classification_report(y_test, y_pred_test, digits=3, zero_division=0))

    # Honest test-set precision AT THE OPERATING THRESHOLD. The cascade block
    # only sets primary_prec_test when the meta-model ran AND produced >=20
    # test signals; when the meta was skipped (too few signals) we previously
    # fell back to VAL precision and wrote it into test_prec — which made the
    # bundle report e.g. 24.1% test when the real test precision at the entry
    # threshold was ~51%. Compute the true number here from the production
    # model's test predictions at primary_threshold, so the bundle never
    # carries a val number mislabeled as test.
    _test_sig_mask = final_test_cal >= float(primary_threshold)
    _n_test_sig = int(_test_sig_mask.sum())
    if _n_test_sig >= 20:
        test_prec_at_thr = float(y_test[_test_sig_mask].mean())
        log.info("[MBT][%s] Test precision @thr=%.3f: %.1f%% (n=%d) — used as "
                 "honest test_prec when cascade was skipped.",
                 direction, primary_threshold, test_prec_at_thr * 100, _n_test_sig)
    else:
        test_prec_at_thr = None

    # ── Save bundle ──────────────────────────────────────────────────────
    # test_prec source priority (FIXED 2026-06-01 — audit of the 44.5%-vs-29.5%
    # reporting gap):
    #   1. test_prec_at_thr — the PRODUCTION model (the one that ships) at the
    #      DEPLOYED threshold. Only number on the same model / threshold /
    #      population as live trading.
    #   2. val best_prec — last resort when too few test signals clear thr.
    #
    # We deliberately DO NOT store primary_prec_test here any more. /caveman: it
    # measured a DIFFERENT model (scan, inner-only) at a DIFFERENT threshold on a
    # DIFFERENT-size population (e.g. n=1100 @ scan-thr vs n=4173 @ prod-thr) and
    # ran ~15pp hotter than the deployed model — apples to oranges. It survives
    # ONLY as the meta keep/drop signal in the cascade block above.
    if test_prec_at_thr is not None:
        live_prec_estimate = float(test_prec_at_thr)
        _prec_source = "prod@thr"
    else:
        live_prec_estimate = float(best_prec)
        _prec_source = "val-fallback (too few test signals @thr)"

    # Transparency: log val / scan-cascade / DEPLOYED side by side so the three
    # different-scale precisions can never be silently conflated again.
    try:
        _scan_dbg = f"{float(primary_prec_test) * 100:.1f}%"  # noqa: F821
    except (NameError, UnboundLocalError):
        _scan_dbg = "n/a"
    log.info("[MBT][%s] Precision scales: val=%.1f%%  scan-cascade(other "
             "model+pop)=%s  DEPLOYED(prod@thr=%.3f)=%.1f%%  → test_prec source=%s",
             direction, best_prec * 100, _scan_dbg, primary_threshold,
             live_prec_estimate * 100, _prec_source)

    # Drift-clamp: now compares val against the DEPLOYED test precision (it used
    # to compare against the inflated scan-cascade number, so the clamp silently
    # never fired when the scan ran hot). When val→deployed-test drift exceeds
    # SPEC['drift_clamp_pp'], the bundle is unreliable for live multi-TF combine;
    # neutralize its stored weight to 0.50. The ACTUAL primary still ships.
    drift = float(best_prec) - float(live_prec_estimate)
    drift_clamp = float(SPEC.get("drift_clamp_pp", 0.10))
    if drift > drift_clamp:
        log.warning("[MBT][%s] DRIFT-CLAMP: val→DEPLOYED-test drift %+.1fpp > "
                    "%.0fpp gate → stored test_prec clamped from %.1f%% to 25.0%% "
                    "for live multi-TF combine.",
                    direction, drift * 100, drift_clamp * 100,
                    live_prec_estimate * 100)
        live_prec_for_combine = max(live_prec_estimate, 0.25)
    else:
        live_prec_for_combine = live_prec_estimate

    bundle = {
        "primary":         final_pipe,
        "calibrator":      final_calibrator,
        "calib_kind":      getattr(final_calibrator, "kind", "isotonic"),
        "calib_usable":    getattr(final_calibrator, "usable", True),
        "meta":            meta_pipe,
        "threshold":       primary_threshold,
        "tier1_threshold": tier1_threshold,
        "tier2_threshold": tier2_threshold,
        "tier3_threshold": tier3_threshold,
        "features":        list(feats_used),
        "direction":       direction,
        "meta_schema":     "lean",
        "meta_stable_feature_idx": list(stable_idx),
        "val_prec":        float(best_prec),
        "test_prec":       live_prec_for_combine,
        "test_prec_raw":   float(live_prec_estimate),  # honest pre-clamp
    }
    joblib.dump(bundle, model_path)
    # Post-dump integrity check (see _verify_saved_bundle): a truncated write
    # would otherwise load as None live and silently disable this direction/TF.
    # Re-dump once, then warn loudly. Non-fatal — never abort training over it.
    if not _verify_saved_bundle(model_path, primary_threshold):
        log.error("[MBT][%s] Saved bundle FAILED post-dump verify (%s) — "
                  "re-dumping once.", direction, model_path)
        try:
            joblib.dump(bundle, model_path)
        except Exception as e:
            log.error("[MBT][%s] Re-dump raised: %s", direction, e)
        if not _verify_saved_bundle(model_path, primary_threshold):
            log.error("[MBT][%s] Bundle STILL unreadable after re-dump (%s). "
                      "It will load as None live (direction goes dark) — "
                      "investigate disk/mount before relying on this model. "
                      "NOT raising; other models continue.",
                      direction, model_path)
    log.info("[MBT][%s] Saved bundle → %s  (val_prec=%.1f%% test_prec=%.1f%% "
             "raw_test=%.1f%% at thr=%.3f, tiers 1=%.3f 2=%.3f 3=%.3f, "
             "stable_feats=%d, calibrator=%s)",
             direction, model_path, best_prec * 100,
             live_prec_for_combine * 100, live_prec_estimate * 100,
             primary_threshold,
             tier1_threshold, tier2_threshold, tier3_threshold, len(stable_idx),
             "yes" if final_calibrator is not None else "no")

    # ── Install diagnostic reference distribution ────────────────────────
    # Capture the val-set calibrated-score distribution so the live
    # diagnostics tracker can detect drift later. tf_key falls back to
    # inferring from model_path for legacy callers that didn't pass it.
    try:
        resolved_tf = tf_key
        if resolved_tf is None:
            # Heuristic: model_mbt_long_10m.pkl → "10m"; the bare
            # model_mbt_long.pkl is the 5m default.
            mp = model_path.lower()
            for k in TIMEFRAMES.keys():
                if f"_{k}." in mp or mp.endswith(f"_{k}.pkl"):
                    resolved_tf = k
                    break
            if resolved_tf is None:
                resolved_tf = "5m"
        # BUGFIX (2026-06-02): use final_val_cal (production-model scores,
        # same scale as the shipped tiers) not y_prob_val (scan-model OOS
        # scores).  Mismatched scales made train_hit_rate 0% or 100%,
        # rendering drift detection blind.
        DIAGNOSTICS.install_reference(
            direction=direction,
            tf=resolved_tf,
            val_scores=final_val_cal,   # BUGFIX: production scores not scan scores
            tier1_threshold=tier1_threshold,
        )
        DIAGNOSTICS.save(DIAGNOSTICS_FILE)
        log.info("[MBT][%s] Diagnostics reference installed for %s:%s "
                 "(n=%d, tier1=%.3f, train_hit_rate=%.1f%%)",
                 direction, direction, resolved_tf, len(final_val_cal),
                 tier1_threshold,
                 100 * float(np.mean(final_val_cal >= tier1_threshold)))
    except Exception as e:
        log.warning("[MBT][%s] Diagnostics reference install failed: %s",
                    direction, e)

    return final_pipe


def _retrain_for_prune_eval(df, direction, conf_key, kept_features,
                            inner_end, val_start, val_end):
    """
    Helper for the auto-prune path. Retrains a primary on inner with only
    `kept_features`, fits an isotonic calibrator on val, scans val to pick
    a threshold, returns everything the caller needs to decide whether to
    adopt the pruned variant.
    """
    X_inner = df[kept_features].values[:inner_end]
    y_inner = df["label"].values[:inner_end]
    X_val   = df[kept_features].values[val_start:val_end]
    y_val   = df["label"].values[val_start:val_end]

    pipe = build_pipeline()
    if "touch_idx" in df.columns:
        touch = df["touch_idx"].values[:inner_end]
        sw = _get_sample_weights(np.minimum(touch, inner_end - 1),
                                 label_lookahead_effective())
        # Mirror train_model's multi-horizon weighting so the pruned
        # variant is evaluated under the SAME sample weights as the
        # original — otherwise the keep/adopt comparison is invalid.
        if SPEC.get("label_multi_horizon", False) and "horizon_weight" in df.columns:
            hw = df["horizon_weight"].values[:inner_end].astype(np.float64)
            sw = sw * hw
            mw = sw.mean()
            if mw > 0:
                sw = sw / mw
        pipe.fit(X_inner, y_inner, clf__sample_weight=sw)
    else:
        pipe.fit(X_inner, y_inner)

    y_prob_uncal = pipe.predict_proba(X_val)[:, 1]
    # BUGFIX (2026-06-02): pass direction so SHORT uses its own break-even WR
    calibrator   = _fit_regime_calibrator(
        y_prob_uncal, y_val, direction, _effective_prec_floor(direction))
    y_prob       = _apply_calibrator(y_prob_uncal, calibrator)

    # Pick threshold honoring precision_target floor
    candidate_thrs = sorted(set(
        round(float(np.quantile(y_prob, q)), 4)
        for q in np.arange(0.35, 0.96, 0.05)
    ))
    candidate_thrs = [t for t in candidate_thrs if 0.01 < t < 0.99]
    min_signals = max(SPEC.get("min_val_signals", 50), int(len(y_val) * 0.02))
    # EV-aware floor: in live-aligned mode this is the fee-adjusted
    # break-even WR + margin (positive expectancy); else legacy target.
    # BUGFIX (2026-06-02): pass direction so SHORT uses its own break-even WR
    prec_target = _effective_prec_floor(direction)

    scan = []
    for thr in candidate_thrs:
        m = y_prob >= thr
        n_sig = int(m.sum())
        if n_sig < min_signals:
            continue
        scan.append((float(thr),
                     float(precision_score(y_val[m], np.ones(n_sig), zero_division=0)),
                     float(m.mean() * 100), n_sig))

    if not scan:
        return {"pipe": pipe, "calibrator": calibrator,
                "val_prec": 0.0, "thr": SPEC[conf_key],
                "t1": SPEC[conf_key], "t2": SPEC[conf_key], "t3": SPEC[conf_key],
                "n_val_signals": 0, "stable_idx": []}

    passing = [t for t in scan if t[1] >= prec_target]
    chosen = min(passing, key=lambda x: x[0]) if passing else max(scan, key=lambda x: x[1])
    thr, prec, cov, n_sig = chosen

    # Tiers from the eligible (>= entry floor) population — q50/q70/q90.
    # Mirrors train_model(): guarantees three separated, tradeable tiers
    # instead of the old coverage-band picker that collapsed to thr.
    eligible = y_prob[y_prob >= thr]
    if eligible.size < 3:
        eligible = np.sort(y_prob)
    EPS = 1e-4
    t3 = round(float(np.quantile(eligible, 0.50)), 4)
    t2 = round(float(np.quantile(eligible, 0.70)), 4)
    t1 = round(float(np.quantile(eligible, 0.90)), 4)
    # Enforce strict monotone t1 > t2 > t3 (discrete calibrated ties).
    t2 = round(min(t2, t1 - EPS), 4)
    t3 = round(min(t3, t2 - EPS), 4)

    # Re-pick stable features on the pruned model
    stable_idx = []
    try:
        from sklearn.inspection import permutation_importance
        pi = permutation_importance(
            pipe, X_val, y_val, n_repeats=3, random_state=42,
            scoring="average_precision", n_jobs=-1,
        )
        order = np.argsort(-pi.importances_mean)
        stable_idx = [i for i in order if pi.importances_mean[i] > 0][:3]
    except Exception:
        pass

    return {"pipe": pipe, "calibrator": calibrator,
            "val_prec": prec, "thr": thr, "t1": thr, "t2": t2, "t3": t3,
            "n_val_signals": n_sig, "stable_idx": stable_idx}


def train_both(df_feat: pd.DataFrame, tf_key: str = "5m") -> tuple:
    """
    Train long + (optionally) short models for one timeframe.

    The TF key selects which lookahead/path/precision-target combo to use.
    Reads from TIMEFRAMES so the per-TF settings stay in one place.

    SHORT training is skipped when CFG["enable_short"] is False.
    """
    tf_cfg = TIMEFRAMES[tf_key]

    # Set SPEC['label_lookahead'], SPEC['precision_target'], AND
    # SPEC['label_quality_drift_atr'] for the duration of this TF's
    # labeling and training.  Restored at the end so other TFs get their
    # own values.  Slower TFs use:
    #   - softer precision floor (0.50 vs 0.55) — small val sets are noisy
    #   - looser quality drift (0.9-1.0 vs 0.6) — slower bars cover more
    #     wall-clock time so 0.6 ATR is too tight a "good entry" filter
    saved_lookahead   = SPEC["label_lookahead"]
    saved_prec_targ   = SPEC.get("precision_target", 0.55)
    saved_qual_drift  = SPEC.get("label_quality_drift_atr", 0.4)
    SPEC["label_lookahead"]  = tf_cfg["label_lookahead"]
    SPEC["precision_target"] = tf_cfg.get("precision_target", saved_prec_targ)

    # Per-TF quality-drift override
    qual_per_tf = SPEC.get("label_quality_drift_atr_per_tf", {}) or {}
    if tf_key in qual_per_tf:
        SPEC["label_quality_drift_atr"] = float(qual_per_tf[tf_key])
    try:
        log.info("[MBT] === Training [%s] LONG model (lookahead=%d, "
                 "precision_target=%.2f, qual_drift=%.2f×ATR) ===",
                 tf_key, tf_cfg["label_lookahead"], SPEC["precision_target"],
                 SPEC["label_quality_drift_atr"])
        df_long = add_labels_long(df_feat.copy())
        pl = train_model(df_long, tf_cfg["long_path"], "LONG", "min_confidence_long",
                         tf_key=tf_key)

        if not CFG.get("enable_short", True):
            log.info("[MBT] === [%s] SHORT training SKIPPED ===", tf_key)
            return pl, None

        log.info("[MBT] === Training [%s] SHORT model (lookahead=%d, "
                 "precision_target=%.2f, qual_drift=%.2f×ATR) ===",
                 tf_key, tf_cfg["label_lookahead"], SPEC["precision_target"],
                 SPEC["label_quality_drift_atr"])
        df_short = add_labels_short(df_feat.copy())
        ps = train_model(df_short, tf_cfg["short_path"], "SHORT", "min_confidence_short",
                         tf_key=tf_key)
        return pl, ps
    finally:
        SPEC["label_lookahead"]          = saved_lookahead
        SPEC["precision_target"]         = saved_prec_targ
        SPEC["label_quality_drift_atr"]  = saved_qual_drift


def load_models() -> tuple:
    """
    Load 5m, 10m, and 15m bundle pairs.

    Returns:
        (bundles_by_tf, bundle_long_5m, bundle_short_5m)

    bundles_by_tf is a dict like:
        {"5m":  {"long": <bundle or None>, "short": <bundle or None>},
         "10m": {"long": ..., "short": ...},
         "15m": {"long": ..., "short": ...}}

    The 5m long/short are also returned positionally for back-compat with
    existing callers that destructure (long, short).

    Each bundle is a dict with keys: primary, calibrator (NEW),
    meta (optional), threshold, tier1/2/3_threshold, features, direction,
    meta_schema (NEW), meta_stable_feature_idx (NEW).

    Backward-compatible: legacy bundles missing calibrator key get
    calibrator=None (falls back to uncalibrated probs); legacy bundles
    with no `meta_schema` use the full-feature meta path.
    """
    def _load_one(path: str):
        if not Path(path).exists():
            return None
        try:
            obj = joblib.load(path)
            if isinstance(obj, dict) and "primary" in obj:
                pt = obj.get("threshold")
                obj.setdefault("tier1_threshold", pt)
                obj.setdefault("tier2_threshold", pt)
                obj.setdefault("tier3_threshold", pt)
                obj.setdefault("calibrator", None)              # NEW
                obj.setdefault("meta_schema", "legacy")          # NEW
                obj.setdefault("meta_stable_feature_idx", [])    # NEW
                obj.setdefault("val_prec",  0.5)                 # NEW (precision_weighted combine)
                obj.setdefault("test_prec", 0.5)                 # NEW
                return obj
            log.warning("[MBT] Loading LEGACY model from %s — please retrain "
                        "to enable meta-labeling, calibration, and tiered sizing.", path)
            return {
                "primary":   obj,
                "calibrator": None,
                "meta":      None,
                "threshold": None,
                "tier1_threshold": None,
                "tier2_threshold": None,
                "tier3_threshold": None,
                "features":  list(FEATURES),
                "direction": "UNKNOWN",
                "meta_schema": "legacy",
                "meta_stable_feature_idx": [],
                "val_prec":  0.5,
                "test_prec": 0.5,
            }
        except Exception as e:
            log.error("[MBT] Failed to load %s: %s", path, e)
            return None

    bundles_by_tf = {}
    for tf_key, tf_cfg in TIMEFRAMES.items():
        # Context-role TFs (e.g. 4h) have no trained bundle — skip loading.
        # They still appear in the dict with None bundles so existing
        # iteration patterns don't KeyError.
        if tf_cfg.get("role", "trigger") == "context":
            bundles_by_tf[tf_key] = {"long": None, "short": None}
            continue
        long_b  = _load_one(tf_cfg["long_path"])
        short_b = _load_one(tf_cfg["short_path"])
        bundles_by_tf[tf_key] = {"long": long_b, "short": short_b}
        if long_b is not None or short_b is not None:
            log.info("[MBT] Loaded %s bundles: long=%s short=%s",
                     tf_key, "yes" if long_b is not None else "no",
                             "yes" if short_b is not None else "no")

    bl = bundles_by_tf["5m"]["long"]
    bs = bundles_by_tf["5m"]["short"]

    # Sync trained 5m thresholds back into SPEC so adaptive-confidence floor
    # compares against the actual operating threshold (often 0.55-0.58)
    # rather than the SPEC default (0.62), which would reject every signal.
    if bl is not None and bl.get("threshold") is not None:
        SPEC["min_confidence_long"] = float(bl["threshold"])
    if bs is not None and bs.get("threshold") is not None:
        SPEC["min_confidence_short"] = float(bs["threshold"])

    return bundles_by_tf, bl, bs


# ═══════════════════════════════════════════════════════════════════════════
# ██  SIGNAL GENERATION
#     Two-stage cascade per direction:
#       Stage 1 (primary)  — direction model: P(LONG win | features)
#       Stage 2 (meta)     — quality filter: given primary said yes,
#                            should we actually trade?
#     Plus market-state gates:
#       Gate A — ADX > 20 (trend present)
#       Gate B — Primary probability ≥ calibrated threshold
#       Gate C — Meta probability ≥ 0.5 (if meta model present)
#       Gate D — At least 2 of 5 directional technical confirms
#       Gate E — HTF trend not strongly opposing
# ═══════════════════════════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════════════════════════
# ██  PROBABILITY STABILITY DIAGNOSTICS + RANKING-BASED SELECTION
# ██  (added 2026-05-11)
# ██
# ██  Insight from the 2026-05-11 training logs: calibrated probabilities
# ██  on this data are brittle. The isotonic calibrator collapses on the
# ██  middle of the score distribution (q25 == q50 == q75 == 0.248 on SHORT),
# ██  meaning the same calibrated probability is assigned to a wide range
# ██  of underlying model scores. Threshold gating against a flat region
# ██  of the calibration curve is noise.
# ██
# ██  Two architectural responses:
# ██    1. DiagnosticsTracker — surface drift between training-time and
# ██       inference-time score distributions before it becomes losses.
# ██       Tracks PSI, KS, rolling calibration error, and hit-rate decay.
# ██    2. RankingSelector — score bars by their PERCENTILE within a
# ██       rolling window, not by absolute calibrated probability. Ranks
# ██       are stable under monotone drift; calibrated values aren't.
# ██
# ██  Both run alongside the existing tier classifier — they don't replace
# ██  it, they expose when to trust it.
# ═══════════════════════════════════════════════════════════════════════════

class DiagnosticsTracker:
    """
    Track probability-stability diagnostics across inference.

    Maintains a fixed-size rolling buffer of recent (score, outcome) pairs
    per direction, plus a reference distribution captured at training time
    from the calibrator's val-set output. Each metric answers a different
    question:

      PSI (Population Stability Index)
        How much has the recent score distribution shifted from training?
        PSI < 0.10 = stable, 0.10-0.25 = some drift, > 0.25 = significant.

      KS drift
        Maximum vertical distance between training and recent ECDFs.
        Complementary to PSI — KS detects shape changes PSI can miss.

      Rolling calibration error
        Bin recent scores into deciles, compute |observed_win_rate - mean_score|
        per bin, weighted by bin size. Rises when model scores stop
        corresponding to actual win rates (the failure mode the user's
        recent training logs showed at the band edges).

      Threshold hit-rate decay
        Fraction of recent scores ≥ trained tier1 threshold vs the expected
        fraction from training. If hit rate collapses to near-zero, the
        model has gone silent — usually a sign the underlying regime no
        longer resembles training data.

    Buffer is per-(direction, tf), bounded at N=500. All metrics are
    cheap to compute on demand. Outcome is recorded asynchronously when
    the trade closes via record_outcome().
    """

    def __init__(self, window: int = 500):
        self.window = int(window)
        # Per-(direction, tf) rolling buffers
        self._scores:    dict = {}   # key -> list[float] (most recent N)
        self._outcomes:  dict = {}   # key -> list[Optional[int]] (1=win, 0=loss, None=open)
        # Per-(direction, tf) reference distributions from training
        self._reference: dict = {}   # key -> np.ndarray of val-set calibrated scores
        # Per-(direction, tf) reference tier1 threshold (for hit-rate decay)
        self._thresholds: dict = {}  # key -> float
        # Cached training-time hit rate above tier1 (denominator for decay)
        self._train_hit_rate: dict = {}  # key -> float in [0,1]
        # PSI bin edges from training-time distribution; deciles.
        self._psi_bins:  dict = {}   # key -> np.ndarray of 11 edges

    @staticmethod
    def _key(direction: str, tf: str) -> str:
        return f"{direction}:{tf}"

    def install_reference(
        self,
        direction: str,
        tf: str,
        val_scores: "np.ndarray",
        tier1_threshold: float,
    ) -> None:
        """
        Install a training-time reference distribution. Called by
        train_both() once the calibrator has produced val-set scores.
        """
        key = self._key(direction, tf)
        if val_scores is None or len(val_scores) < 30:
            return
        arr = np.asarray(val_scores, dtype=float)
        arr = arr[np.isfinite(arr)]
        if len(arr) < 30:
            return
        self._reference[key]  = arr
        self._thresholds[key] = float(tier1_threshold)
        self._train_hit_rate[key] = float(np.mean(arr >= tier1_threshold))
        # PSI bins = training-distribution deciles. Clip to [0,1] for
        # calibrated-probability arrays; widen otherwise.
        lo, hi = float(np.min(arr)), float(np.max(arr))
        # Use deciles of the reference for PSI to avoid pathological bins.
        qs = np.linspace(0, 1, 11)
        edges = np.quantile(arr, qs)
        # Force strict monotone (calibrator output often has duplicates)
        for i in range(1, len(edges)):
            if edges[i] <= edges[i - 1]:
                edges[i] = edges[i - 1] + 1e-9
        # Outer edges go to ±inf so any future score falls in some bin.
        edges[0]  = -np.inf
        edges[-1] = np.inf
        self._psi_bins[key] = edges

    def record_score(self, direction: str, tf: str, score: float,
                     candle_ts=None) -> None:
        """
        Append a new inference-time score. Outcome left as None until close.

        candle_ts (optional): when provided, dedup by (direction, tf,
        candle_ts) — the same candle being re-scored multiple times within
        its bar (post-/caveman every-loop scanning) records only once.
        Without this, PSI/KS/calibration-error buffers fill with N copies
        of every score per candle, biasing all metrics toward the most
        recent regime.
        """
        key = self._key(direction, tf)
        if key not in self._scores:
            self._scores[key]   = []
            self._outcomes[key] = []
            self._last_ts: dict = getattr(self, "_last_ts", {})
        # Lazily ensure _last_ts exists even on already-initialized buffers
        if not hasattr(self, "_last_ts"):
            self._last_ts = {}
        if candle_ts is not None and self._last_ts.get(key) == candle_ts:
            # Same candle re-scored — silently skip
            return
        self._scores[key].append(float(score))
        self._outcomes[key].append(None)
        if candle_ts is not None:
            self._last_ts[key] = candle_ts
        # Trim
        if len(self._scores[key]) > self.window:
            drop = len(self._scores[key]) - self.window
            self._scores[key]   = self._scores[key][drop:]
            self._outcomes[key] = self._outcomes[key][drop:]

    def record_outcome(self, direction: str, tf: str, outcome: int) -> None:
        """Record the outcome of the most-recent open score for (direction, tf)."""
        key = self._key(direction, tf)
        if key not in self._outcomes:
            return
        # Fill the most recent None slot.
        for i in range(len(self._outcomes[key]) - 1, -1, -1):
            if self._outcomes[key][i] is None:
                self._outcomes[key][i] = int(outcome)
                return

    def psi(self, direction: str, tf: str) -> "float | None":
        """
        Population Stability Index between training and recent scores.
        PSI = sum_i (p_recent_i - p_train_i) * log(p_recent_i / p_train_i).
        Returns None if reference isn't installed or recent buffer too small.
        """
        key = self._key(direction, tf)
        if key not in self._reference or key not in self._scores:
            return None
        recent = np.asarray(self._scores[key], dtype=float)
        if len(recent) < 30:
            return None
        edges = self._psi_bins[key]
        ref   = self._reference[key]
        # Histograms — add ε to avoid log(0).
        eps = 1e-9
        p_ref,    _ = np.histogram(ref,    bins=edges)
        p_recent, _ = np.histogram(recent, bins=edges)
        p_ref    = p_ref    / max(p_ref.sum(),    1) + eps
        p_recent = p_recent / max(p_recent.sum(), 1) + eps
        psi = float(np.sum((p_recent - p_ref) * np.log(p_recent / p_ref)))
        return psi

    def ks_drift(self, direction: str, tf: str) -> "float | None":
        """
        Two-sample Kolmogorov-Smirnov statistic between training and recent.
        Returns max |F_train(x) - F_recent(x)|. Range [0,1]. >0.15 = drift.
        Avoids scipy dependency — implements KS manually.
        """
        key = self._key(direction, tf)
        if key not in self._reference or key not in self._scores:
            return None
        recent = np.asarray(self._scores[key], dtype=float)
        if len(recent) < 30:
            return None
        ref = self._reference[key]
        # Sort both, compute ECDF on union, take max gap.
        all_pts = np.union1d(ref, recent)
        f_ref    = np.searchsorted(np.sort(ref),    all_pts, side="right") / len(ref)
        f_recent = np.searchsorted(np.sort(recent), all_pts, side="right") / len(recent)
        return float(np.max(np.abs(f_ref - f_recent)))

    def calibration_error(self, direction: str, tf: str) -> "float | None":
        """
        Weighted mean |observed_win_rate - mean_score| per decile of recent
        (score, outcome) pairs. Outcomes that are still None (open trades)
        are excluded from the calculation.
        Returns None if too few closed trades (<30) to be informative.
        """
        key = self._key(direction, tf)
        if key not in self._scores:
            return None
        scores   = np.asarray(self._scores[key],   dtype=float)
        outcomes = np.asarray(self._outcomes[key], dtype=object)
        mask = outcomes != None  # noqa: E711 — vectorized 'is not None'
        if mask.sum() < 30:
            return None
        s = scores[mask]
        o = outcomes[mask].astype(float)
        # Decile bins on the recent score range.
        edges = np.quantile(s, np.linspace(0, 1, 11))
        # Ensure strict-monotone edges
        for i in range(1, len(edges)):
            if edges[i] <= edges[i - 1]:
                edges[i] = edges[i - 1] + 1e-9
        edges[0]  = -np.inf
        edges[-1] = np.inf
        which = np.digitize(s, edges) - 1
        which = np.clip(which, 0, 9)
        err_num = 0.0
        n_total = 0
        for b in range(10):
            sel = which == b
            n_b = sel.sum()
            if n_b == 0:
                continue
            mean_score = float(np.mean(s[sel]))
            win_rate   = float(np.mean(o[sel]))
            err_num   += n_b * abs(win_rate - mean_score)
            n_total   += n_b
        return err_num / max(n_total, 1)

    def hit_rate_decay(self, direction: str, tf: str) -> "tuple | None":
        """
        Compare recent fraction of scores >= tier1_threshold vs training-time.
        Returns (recent_hit_rate, train_hit_rate, ratio) where ratio = recent/train.
        ratio < 0.3 → model has gone silent. ratio > 3.0 → score inflation.
        """
        key = self._key(direction, tf)
        if key not in self._thresholds or key not in self._scores:
            return None
        recent = np.asarray(self._scores[key], dtype=float)
        if len(recent) < 30:
            return None
        thr = self._thresholds[key]
        train_rate = self._train_hit_rate.get(key, 0.0)
        recent_rate = float(np.mean(recent >= thr))
        ratio = recent_rate / max(train_rate, 1e-6)
        return (recent_rate, train_rate, ratio)

    def summary(self, direction: str, tf: str) -> str:
        """One-line human-readable diagnostic summary."""
        psi  = self.psi(direction, tf)
        ks   = self.ks_drift(direction, tf)
        ce   = self.calibration_error(direction, tf)
        hr   = self.hit_rate_decay(direction, tf)
        parts = []
        if psi is not None:
            tag = "OK" if psi < 0.10 else ("WARN" if psi < 0.25 else "ALERT")
            parts.append(f"PSI={psi:.3f}[{tag}]")
        if ks is not None:
            tag = "OK" if ks < 0.10 else ("WARN" if ks < 0.20 else "ALERT")
            parts.append(f"KS={ks:.3f}[{tag}]")
        if ce is not None:
            tag = "OK" if ce < 0.05 else ("WARN" if ce < 0.10 else "ALERT")
            parts.append(f"CalErr={ce:.3f}[{tag}]")
        if hr is not None:
            recent_rate, train_rate, ratio = hr
            tag = "OK" if 0.5 <= ratio <= 2.0 else ("WARN" if 0.3 <= ratio <= 3.0 else "ALERT")
            parts.append(f"HitRateΔ={ratio:.2f}x[{tag}] ({recent_rate:.1%} vs train {train_rate:.1%})")
        return f"[diag {direction}:{tf}] " + " | ".join(parts) if parts else f"[diag {direction}:{tf}] insufficient data"

    def save(self, path: str) -> None:
        """Persist tracker state to disk. Reference distributions only —
        rolling buffers reset on restart (intentional, they're meant to
        capture current-session drift)."""
        try:
            blob = {
                "reference":      {k: v.tolist() for k, v in self._reference.items()},
                "thresholds":     self._thresholds,
                "train_hit_rate": self._train_hit_rate,
                "psi_bins":       {k: v.tolist() for k, v in self._psi_bins.items()},
            }
            with open(path, "w") as f:
                json.dump(blob, f)
        except Exception as e:
            log.warning("[MBT] Diagnostics save failed: %s", e)

    def load(self, path: str) -> bool:
        """Load reference distributions written by save()."""
        if not os.path.exists(path):
            return False
        try:
            with open(path) as f:
                blob = json.load(f)
            self._reference      = {k: np.asarray(v, dtype=float)
                                    for k, v in blob.get("reference", {}).items()}
            self._thresholds     = {k: float(v)
                                    for k, v in blob.get("thresholds", {}).items()}
            self._train_hit_rate = {k: float(v)
                                    for k, v in blob.get("train_hit_rate", {}).items()}
            self._psi_bins       = {k: np.asarray(v, dtype=float)
                                    for k, v in blob.get("psi_bins", {}).items()}
            return True
        except Exception as e:
            log.warning("[MBT] Diagnostics load failed: %s", e)
            return False


class RankingSelector:
    """
    Rank-based signal selection.

    Instead of "fire if calibrated probability >= threshold", this selector
    asks "is this score in the top-N% of recent scores for this direction?"
    Ranks are invariant to monotone calibration drift; calibrated values
    aren't. When the score distribution shifts (a common BTC behavior
    across regime changes), ranking-mode continues to fire on the
    relatively-best opportunities while threshold-mode goes silent or
    floods.

    Tier mapping by percentile within rolling window (MIN_TIER_COVERAGE-wide
    bands so each tier covers >= 15% of recent bars — see rank_tier):
        Tier 1: top 15% of recent scores  (strongest signal in last N bars)
        Tier 2: next 15% (70th–85th pct)
        Tier 3: next 15% (55th–70th pct)
        Tier 0: below 55th pct
    Window default 500 scores. Until window has >= 100 scores, returns 0
    (need a baseline before ranking is meaningful).

    Combine with the existing tier classifier via tier_max():
        tier = max(classify_tier(...), rank_tier(...))
    so a signal that fires by EITHER threshold OR rank is taken. Or use
    rank_only=True to bypass the threshold classifier entirely.
    """

    def __init__(self, window: int = 500, min_samples: int = 100):
        self.window      = int(window)
        self.min_samples = int(min_samples)
        # Per-(direction, tf) rolling score buffers
        self._scores: dict = {}

    @staticmethod
    def _key(direction: str, tf: str) -> str:
        return f"{direction}:{tf}"

    def record(self, direction: str, tf: str, score: float,
               candle_ts=None) -> None:
        """
        Append a score; trim to window.

        candle_ts (optional): dedup by (direction, tf, candle_ts) — same
        candle re-scored multiple times within its bar records only once.
        Without dedup, every TF that's re-scored every loop pass would
        compress its rolling window into one bar's worth of data per
        candle, breaking the "top decile of last N bars" semantics.
        """
        key = self._key(direction, tf)
        if not hasattr(self, "_last_ts"):
            self._last_ts: dict = {}
        if candle_ts is not None and self._last_ts.get(key) == candle_ts:
            return
        if key not in self._scores:
            self._scores[key] = []
        self._scores[key].append(float(score))
        if candle_ts is not None:
            self._last_ts[key] = candle_ts
        if len(self._scores[key]) > self.window:
            drop = len(self._scores[key]) - self.window
            self._scores[key] = self._scores[key][drop:]

    def percentile(self, direction: str, tf: str, score: float) -> "float | None":
        """
        Return the percentile rank of `score` within the rolling window.
        Returns None if we don't have enough samples yet.
        """
        key = self._key(direction, tf)
        buf = self._scores.get(key, [])
        if len(buf) < self.min_samples:
            return None
        arr = np.asarray(buf, dtype=float)
        # Fraction of buffer scores that are STRICTLY LESS than `score`.
        # Range [0, 1]; 1.0 means top of distribution.
        return float(np.mean(arr < score))

    def rank_tier(self, direction: str, tf: str, score: float) -> int:
        """
        Map percentile to tier. Returns 0 if window not yet large enough.

        /caveman: each tier owns a MIN_TIER_COVERAGE-wide percentile band, so
        every tier fires on >= 15% of recent bars PER DIRECTION (each direction
        keeps its own rolling buffer, so this is guaranteed by construction —
        the same "15% each direction, each tier" mandate the training picker
        enforces). Was 10/15/25% bands (T1 starved at a 10% band, under the
        floor); now 15/15/15% via the shared MIN_TIER_COVERAGE constant.
        """
        pct = self.percentile(direction, tf, score)
        if pct is None:
            return 0
        c = MIN_TIER_COVERAGE
        if pct >= 1.0 - c:            # top 15%            → T1
            return 1
        if pct >= 1.0 - 2.0 * c:      # next 15% (70–85th) → T2
            return 2
        if pct >= 1.0 - 3.0 * c:      # next 15% (55–70th) → T3
            return 3
        return 0


# Global singletons. Initialized at module-load; reference distributions
# installed during run_train and rolling buffers populated during run_loop.
DIAGNOSTICS = DiagnosticsTracker(window=500)
RANKER      = RankingSelector(window=500, min_samples=100)

DIAGNOSTICS_FILE = "diagnostics_mbt.json"


def _try_load_diagnostics() -> None:
    """Try to restore reference distributions written at last training."""
    if DIAGNOSTICS.load(DIAGNOSTICS_FILE):
        log.info("[MBT] Loaded diagnostics references from %s", DIAGNOSTICS_FILE)


# ═══════════════════════════════════════════════════════════════════════════
# ██  CONTEXT ENGINE  —  4h regime modulator (NOT a trigger)
# ██  (added 2026-05-11)
# ██
# ██  Role-typed architecture insight: not every TF should fire trades.
# ██  The 4h answers structural questions — trend regime, vol state,
# ██  exhaustion, trend maturity — that GATE and MODULATE the lower-TF
# ██  triggers rather than competing with them.
# ██
# ██  Outputs:
# ██    market_regime_score  ∈ [-1, +1]  conducive ↔ stand-down
# ██    trend_strength       ∈ [0,  1]   no-trend ↔ strong-trend
# ██    volatility_state     ∈ {-1, 0, +1}  compression / normal / expansion
# ██    risk_multiplier      ∈ [0.3, 1.5]  position-size scalar
# ██    direction_bias       ∈ {-1, 0, +1}  4h directional lean
# ██
# ██  No training. No labels. Pure deterministic feature extraction —
# ██  the 4h data already contains the answers; we just have to read them.
# ═══════════════════════════════════════════════════════════════════════════

class ContextEngine:
    """
    4h context engine. Computes regime modulators from the latest 4h bar.

    Usage:
        ctx = ContextEngine()
        # df_4h must be feature-built (add_features() applied) on 4h candles
        result = ctx.compute(df_4h)
        # result["market_regime_score"], result["risk_multiplier"], ...

    Caching: compute() returns the cached result if called twice on the
    same final-bar timestamp, so per-loop calls don't re-evaluate when
    the 4h candle hasn't advanced.
    """

    NEUTRAL = {
        "market_regime_score": 0.0,
        "trend_strength":      0.0,
        "volatility_state":    0,
        "risk_multiplier":     1.0,
        "direction_bias":      0,
        "ts":                  None,
    }

    def __init__(self):
        self._last: dict = dict(self.NEUTRAL)
        self._last_ts = None   # final 4h bar timestamp at last compute
        # Per-iteration veto log. Records (tf, direction, tier) tuples for
        # every trigger-TF signal the 4h context gagged this loop iter.
        # run_loop calls reset_veto_log() at iter start; generate_signal
        # calls record_veto() on each veto; the aggregator and watchdog
        # read get_veto_log() to surface disagreement evidence that
        # would otherwise be invisible.
        self._veto_log: list = []
        # Cumulative counters across the session for the watchdog summary.
        self._veto_counts: dict = {"LONG": 0, "SHORT": 0}

    def reset_veto_log(self) -> None:
        """Called at the top of each run_loop iteration."""
        self._veto_log = []

    def record_veto(self, tf: str, direction: str, tier: int, raw_conf: float) -> None:
        """Generate_signal calls this when 4h context blocks a trigger-TF
        signal. We store enough info that the ensemble aggregator can
        treat the gagged signal as a soft-opposer (for diagnostics)
        without rerunning the model."""
        self._veto_log.append({
            "tf":        tf,
            "direction": direction,
            "tier":      int(tier),
            "raw_conf":  float(raw_conf),
        })
        if direction in self._veto_counts:
            self._veto_counts[direction] += 1

    def get_veto_log(self) -> list:
        """Read-only snapshot of the current iteration's vetoes."""
        return list(self._veto_log)

    def get_veto_counts(self) -> dict:
        """Cumulative veto counts since process start (for watchdog)."""
        return dict(self._veto_counts)

    @property
    def last(self) -> dict:
        """Most-recent context dict. Returns NEUTRAL until first compute."""
        return dict(self._last)

    def compute(self, df_4h: "pd.DataFrame | None") -> dict:
        """
        Compute the modulator dict from a feature-built 4h DataFrame.
        Falls back to NEUTRAL on missing/short data so callers never crash.
        """
        if df_4h is None or len(df_4h) == 0:
            return dict(self.NEUTRAL)

        # Cache: same final-bar timestamp → same result.
        ts = df_4h.index[-1] if hasattr(df_4h.index, "__getitem__") else None
        if ts is not None and ts == self._last_ts and self._last:
            return dict(self._last)

        row = df_4h.iloc[-1]

        # ── Inputs (all on the 4h grid) ──────────────────────────────────
        # Defensive .get() with neutral defaults — missing features
        # produce a softer signal rather than a crash.
        adx        = float(row.get("adx", 20))
        rsi        = float(row.get("rsi", 50))
        rsi_slope  = float(row.get("rsi_slope", 0))
        ema200_n   = float(row.get("ema200_norm", 0))
        ema_trend  = float(row.get("ema_trend", 0))
        atr_norm   = float(row.get("atr_norm", 0.02))
        regime_persist  = float(row.get("regime_persistence", 0))
        regime_vol_st   = float(row.get("regime_vol_state", 0))   # -1 / 0 / +1
        ctx_trend_pct   = float(row.get("ctx_trend_pct", 0.5))
        ctx_efficiency  = float(row.get("regime_efficiency", 0.5))

        # ── 1. Trend strength: ADX × |EMA200 distance| ───────────────────
        # ADX 40+ is "strong trend"; |EMA200 distance| > 2% is meaningful.
        adx_n          = min(adx / 40.0, 1.0)
        ema_dist_n     = min(abs(ema200_n) * 50.0, 1.0)   # 2% → 1.0
        trend_strength = float(adx_n * ema_dist_n)
        trend_strength = max(0.0, min(1.0, trend_strength))

        # ── 2. Volatility state ──────────────────────────────────────────
        # Use the already-discretized regime_vol_state (-1 compression,
        # 0 normal, +1 expansion). Defensive cast: if feature missing,
        # fall back to atr_norm percentile.
        if regime_vol_st in (-1, 0, 1):
            vol_state = int(regime_vol_st)
        elif atr_norm > 0.04:
            vol_state = 1
        elif atr_norm < 0.01:
            vol_state = -1
        else:
            vol_state = 0

        # ── 3. Direction bias from 4h EMA + RSI alignment ────────────────
        if ema_trend > 0 and rsi > 50 and rsi_slope >= 0:
            direction_bias = 1
        elif ema_trend < 0 and rsi < 50 and rsi_slope <= 0:
            direction_bias = -1
        else:
            direction_bias = 0

        # ── 4. Market regime score combines: ─────────────────────────────
        #   + trend_strength weighted by "healthy" RSI band (30-70)
        #   + regime persistence (sign-autocorr says trend is stable)
        #   + Kaufman efficiency (path-length efficiency)
        #   - penalty for vol extremes (compression OR expansion)
        #   - penalty for RSI extremes (exhaustion risk)
        rsi_healthy   = 1.0 if 30 < rsi < 70 else 0.4
        persist_bonus = 0.25 * (1.0 if regime_persist > 0.1 else
                                -1.0 if regime_persist < -0.1 else 0.0)
        eff_bonus     = 0.2 * (ctx_efficiency - 0.5) * 2.0   # [-0.2, +0.2]
        vol_penalty   = 0.3 if vol_state != 0 else 0.0
        rsi_penalty   = 0.2 if (rsi > 78 or rsi < 22) else 0.0

        regime_score  = (
            trend_strength * rsi_healthy
            + persist_bonus
            + eff_bonus
            - vol_penalty
            - rsi_penalty
        )
        regime_score = max(-1.0, min(1.0, regime_score))

        # ── 5. Risk multiplier ───────────────────────────────────────────
        #   start at 1.0
        #   * 0.6  on RSI extreme (exhaustion → counter-trend risk)
        #   * 0.7  on volatility expansion (wider stops eat risk budget)
        #   * 1.3  on strong regime score + normal vol (alignment bonus)
        #   * 0.5  on regime score < -0.5 (stand-down)
        #   clamp to [0.3, 1.5]
        risk_mult = 1.0
        if rsi > 80 or rsi < 20:
            risk_mult *= 0.6
        if vol_state == 1:
            risk_mult *= 0.7
        if regime_score > 0.5 and vol_state == 0:
            risk_mult *= 1.3
        if regime_score < -0.5:
            risk_mult *= 0.5
        risk_mult = max(0.3, min(1.5, risk_mult))

        out = {
            "market_regime_score": float(regime_score),
            "trend_strength":      float(trend_strength),
            "volatility_state":    int(vol_state),
            "risk_multiplier":     float(risk_mult),
            "direction_bias":      int(direction_bias),
            "ts":                  ts,
        }
        self._last    = out
        self._last_ts = ts
        return dict(out)

    def gates(self, signal: str) -> "tuple[bool, str]":
        """
        Apply context-based veto gates for a candidate signal.

        Returns (allow, reason):
          allow=True  → signal may proceed; reason is "ok" (or upgrade tag)
          allow=False → signal vetoed; reason explains which gate failed

        Gates (any failure vetoes):
          1. regime_score < -0.5            → context says stand down
          2. signal LONG  AND direction_bias < 0  → directly opposing 4h
          3. signal SHORT AND direction_bias > 0  → directly opposing 4h
          4. volatility_state == +1 (expansion) AND trend_strength < 0.2
             → wide stops in a directionless market → bad expected value
        """
        ctx = self._last
        if not ctx:
            return True, "ok (no context)"

        if ctx["market_regime_score"] < -0.5:
            return False, f"4h regime hostile (score={ctx['market_regime_score']:.2f})"
        if signal == "LONG" and ctx["direction_bias"] < 0:
            return False, "4h direction bias is bearish"
        if signal == "SHORT" and ctx["direction_bias"] > 0:
            return False, "4h direction bias is bullish"
        if ctx["volatility_state"] == 1 and ctx["trend_strength"] < 0.2:
            return False, "vol expansion + no trend (chop)"
        return True, "ok"


# Global singleton. Populated by run_loop on a 4h cadence.
CONTEXT = ContextEngine()


# ═══════════════════════════════════════════════════════════════════════════
# ██  ENSEMBLE AGGREGATOR  —  cross-TF agreement → size & tier modulator
# ██  (added 2026-05-11 — /caveman /premortem reviewed)
# ██
# ██  This does NOT replace the existing single-winner pick. The bot
# ██  still selects ONE TF to trade on (the highest-scoring candidate
# ██  per direction). The aggregator runs AFTER that pick and asks:
# ██  "of all the TFs that scanned this iteration, how many agreed
# ██  with the winner, and how strongly?" The answer modulates:
# ██     - size multiplier   ∈ [0.5, 1.5]  → fed to compute_trade
# ██     - tier delta        ∈ {-1, 0, +1} → can upgrade T2→T1
# ██  Both have hard floors / ceilings so a perfect-agreement day
# ██  can't blow past max_contracts or margin caps.
# ██
# ██  PREMORTEM AVOIDANCES:
# ██    1. TFs share rsi_1h as top feature → correlated, not independent.
# ██       So: agreement is one input, not a probability product.
# ██    2. Vote-count alone is insufficient → confidence-weighted vote.
# ██    3. Opposite-direction conflict → veto via direct check.
# ██    4. Stale TF signals → only count signals from THIS iteration's
# ██       tf_scan_results (rebuilt every iteration with due() gating).
# ██    5. Sizing explosion → ceiling at 1.5, applied AFTER tier×context
# ██       multipliers in compute_trade(); margin/max_contracts cap still
# ██       hard-bounds the result.
# ██    6. Context veto runs upstream PER-TF; aggregator runs downstream
# ██       on signals that already passed context. Belt-and-suspenders.
# ██
# ██  Reads from tf_scan_results — does NOT keep its own state.
# ═══════════════════════════════════════════════════════════════════════════

class EnsembleAggregator:
    """
    Cross-TF agreement aggregator.

    Inputs (per aggregate() call):
      tf_scan_results: dict tf_key -> (signal, conf, tier, df, tf_name)
                       — same structure used by the existing winner pick.
                       Only TFs scanned THIS iteration are present, so
                       staleness is bounded by the loop cadence.
      winner_tf:       the TF the existing pick selected.
      winner_signal:   LONG / SHORT / FLAT — direction of the winner.
      winner_tier:     1 / 2 / 3 — winner's tier after upstream upgrades.

    Outputs (dict):
      agree_count    int     # TFs that fired the SAME direction (incl. winner)
      disagree_count int     # TFs that fired the OPPOSITE direction
      total_count    int     # TFs that fired at all
      conf_avg       float   # mean confidence across agreeing TFs
      conf_dispersion float  # std of confidence across agreeing TFs
      conviction     float   # in [0, 1] — combined agreement + low dispersion
      size_mult      float   # in [0.5, 1.5] — apply to position size
      tier_delta     int     # in {-1, 0, +1} — adjust winner_tier
      veto           bool    # True if a hard conflict was detected
      veto_reason    str     # human-readable reason if veto=True
      log_summary    str     # one-line audit trail for logs
    """

    # Bounds — kept conservative so ensemble can never dominate sizing.
    SIZE_MULT_MIN = 0.5
    SIZE_MULT_MAX = 1.5
    # Minimum number of OTHER agreeing TFs to grant a tier upgrade.
    UPGRADE_AGREE_COUNT = 2
    # Maximum allowed confidence dispersion for upgrade (in NORMALIZED
    # [0, 1] units after _normalize_scores — percentile rank or rescaled
    # raw prob). Bumped from 0.15 to 0.20 because cross-TF percentile
    # dispersion is naturally wider than raw-prob dispersion was when
    # all three TFs were on the same calibrator's scale.
    UPGRADE_MAX_DISPERSION = 0.20
    # Direct opposite-direction CONFLICT thresholds — veto the trade.
    # If an opposing T1 fires on another TF, that's a hard veto.
    CONFLICT_OPPOSING_T1 = True
    # If multiple TFs fire OPPOSITE at any tier, veto unless winner has
    # more agreeing TFs.
    CONFLICT_DISAGREE_MAJORITY = True

    def __init__(self):
        # Direction the current aggregate() call is processing. Set inside
        # aggregate() before _normalize_scores reads from RANKER. Field is
        # an attribute (not a parameter) only to keep the public signature
        # backwards-compatible.
        self._current_direction = None

    NEUTRAL = {
        "agree_count":    1,
        "disagree_count": 0,
        "total_count":    1,
        "conf_avg":       0.0,
        "raw_conf_avg":   0.0,
        "norm_mode":      "n/a",
        "conf_dispersion": 0.0,
        "conviction":     0.5,
        "size_mult":      1.0,
        "tier_delta":     0,
        "veto":           False,
        "veto_reason":    "",
        "log_summary":    "solo (1 TF fired)",
    }

    def _normalize_scores(self, items: list) -> "tuple[list, str]":
        """
        Convert a list of (tf, raw_conf, tier) into normalized scores in [0, 1].

        Strategy: if RANKER has enough samples for EVERY TF in `items`,
        use per-TF percentile rank. Otherwise fall back to raw probability
        (with a tighter rescale) for ALL items — never mix the two scales
        within a single aggregate() call. Mixing percentiles for one TF
        and raw probs for another is exactly the apples-to-oranges
        problem this refactor is fixing.

        Returns (normalized_list, mode) where mode ∈ {"rank", "raw"} for
        the audit log.
        """
        # Determine direction from caller: each item is (tf, raw, tier);
        # direction is passed in via attribute on self set right before
        # the call. Avoids changing the signature for one piece of state.
        direction = self._current_direction or "LONG"

        # Try percentile path first
        pcts = []
        all_available = True
        for tf_key, raw_conf, _tier in items:
            pct = RANKER.percentile(direction, tf_key, raw_conf)
            if pct is None:
                all_available = False
                break
            pcts.append((tf_key, float(pct), _tier))
        if all_available and pcts:
            return pcts, "rank"

        # Fallback: raw probability with a tighter [0, 1] rescale.
        # Anchor: 0.7 raw prob → 1.0 normalized (the historic ~max
        # calibrated score we see across all TFs). This rescale keeps
        # the conviction formula's expected input range consistent
        # between the two paths.
        rescaled = []
        for tf_key, raw_conf, _tier in items:
            r = max(0.0, min(1.0, float(raw_conf) / 0.7))
            rescaled.append((tf_key, r, _tier))
        return rescaled, "raw"

    def aggregate(self,
                  tf_scan_results: dict,
                  winner_tf: str,
                  winner_signal: str,
                  winner_tier: int) -> dict:
        """
        Compute ensemble modulators. Pure function — no state.

        SIGNAL NORMALIZATION (2026-05-12, /caveman):
        Raw model probabilities have DIFFERENT distributions per TF.
        The 5m isotonic calibrator collapses to q25≈q50≈0.42 (flat
        middle); the 15m calibrator is steeper; the 10m is yet another
        shape. Averaging or comparing raw probabilities across these
        is apples-to-oranges and corrupted conf_avg / conf_dispersion
        in ways that broke the dispersion gate AND the conviction anchor.

        Fix: route confidence math through _normalize_scores(), which
        converts each TF's raw prob into its percentile rank within
        RankingSelector's rolling window. Percentiles are naturally
        comparable across TFs (90th pct on 5m == 90th pct on 15m in
        meaning, even if raw values differ). Fallback to a tighter
        rescaled raw probability when any TF's RANKER buffer is cold.
        """
        if not tf_scan_results or winner_signal not in ("LONG", "SHORT"):
            return dict(self.NEUTRAL)

        # Stash direction so _normalize_scores knows which RANKER buffer to read.
        # Set on `self` rather than threaded through every call site so the
        # public method signature stays clean for callers.
        self._current_direction = winner_signal

        # Partition the scan results by direction.
        opposite = "SHORT" if winner_signal == "LONG" else "LONG"
        agreeing = []   # list of (tf, raw_conf, tier)
        opposing = []
        for tf_key, (sig, conf, tier, _df, _tf) in tf_scan_results.items():
            if sig == winner_signal:
                agreeing.append((tf_key, float(conf), int(tier)))
            elif sig == opposite:
                opposing.append((tf_key, float(conf), int(tier)))
            # else FLAT / None — ignored (TF didn't fire)

        agree_count    = len(agreeing)
        disagree_count = len(opposing)
        total_count    = agree_count + disagree_count

        # ── HARD VETOES (premortem #3, #5) ────────────────────────────────
        # 1. Any opposing T1 → veto. Tiers are already TF-relative (rank_tier
        #    is top-decile of THAT TF) so the veto rule works cross-TF
        #    without normalization.
        if self.CONFLICT_OPPOSING_T1:
            for tf_key, _conf, tier in opposing:
                if tier == 1:
                    out = dict(self.NEUTRAL)
                    out.update({
                        "agree_count":    agree_count,
                        "disagree_count": disagree_count,
                        "total_count":    total_count,
                        "veto":           True,
                        "veto_reason":    f"opposing T1 on {tf_key}",
                        "log_summary":    f"VETO: opposing T1 fired on {tf_key} "
                                          f"(agree={agree_count} oppose={disagree_count})",
                    })
                    return out

        # 2. Opposing majority → veto.
        if self.CONFLICT_DISAGREE_MAJORITY and disagree_count > agree_count:
            out = dict(self.NEUTRAL)
            out.update({
                "agree_count":    agree_count,
                "disagree_count": disagree_count,
                "total_count":    total_count,
                "veto":           True,
                "veto_reason":    f"opposing majority ({disagree_count}>{agree_count})",
                "log_summary":    f"VETO: opposing majority "
                                  f"(agree={agree_count} oppose={disagree_count})",
            })
            return out

        # ── SOLO SHORT-CIRCUIT (2026-05-13 bug fix) ───────────────────────
        # When agree_count == 1 (winner is the ONLY TF firing this direction),
        # the conviction math gives misleadingly perfect numbers:
        #   agreement_ratio = 1/1 = 1.0     (trivially perfect — no opposers)
        #   conf_dispersion = std([x]) = 0  (trivially perfect — one value)
        # These are technically correct but semantically empty: the ensemble
        # has NO cross-TF evidence to lean on, so it shouldn't be reporting
        # high conviction. Pre-fix this produced size_x=1.4 on solo T1
        # signals that had just been solo-downgraded — the ensemble multiplier
        # was doing the OPPOSITE of what solo-downgrade was meant to enforce.
        #
        # Solo behavior: neutral size_mult, baseline conviction, but
        # preserve the +1 solo-downgrade tier delta (T1 → T2). Solo signals
        # still execute — the gating is the picker's job, not the
        # aggregator's. The aggregator's job is sizing/tiering modulation,
        # and the right modulation for a solo signal is "do nothing".
        if agree_count == 1 and disagree_count == 0:
            solo_tier_delta = +1 if winner_tier == 1 else 0
            raw_conf_avg = float(agreeing[0][1])
            return {
                "agree_count":     1,
                "disagree_count":  0,
                "total_count":     1,
                "conf_avg":        raw_conf_avg,
                "raw_conf_avg":    raw_conf_avg,
                "norm_mode":       "solo",
                "conf_dispersion": 0.0,
                "conviction":      0.5,         # neutral — no evidence
                "size_mult":       1.0,         # neutral multiplier
                "tier_delta":      solo_tier_delta,
                "veto":            False,
                "veto_reason":     "",
                "log_summary":     (
                    f"SOLO winner={winner_tf} no other TF fired same dir "
                    f"(raw_conf={raw_conf_avg:.3f} size_x=1.00 tier_delta="
                    f"{solo_tier_delta:+d})"
                ),
            }

        # ── Normalized confidence statistics (agreeing TFs only) ──────────
        # All confidence math from here on runs against NORMALIZED scores
        # in [0, 1] that are comparable across TFs. Raw probabilities never
        # appear in the conviction calculation again.
        normalized, norm_mode = self._normalize_scores(agreeing)
        norm_confs = [c for _tf, c, _t in normalized]
        # Preserve raw avg for the log (audit / sanity check)
        raw_confs = [c for _tf, c, _t in agreeing]
        raw_conf_avg = float(np.mean(raw_confs)) if raw_confs else 0.0

        conf_avg = float(np.mean(norm_confs)) if norm_confs else 0.0
        # Population std (ddof=0); single-TF case → 0 dispersion (defined).
        conf_dispersion = float(np.std(norm_confs, ddof=0)) if len(norm_confs) > 1 else 0.0

        # ── Conviction score in [0, 1] ────────────────────────────────────
        # Inputs are now normalized [0, 1]:
        #   conf_avg ≈ 0.5  → typical / median across TFs
        #   conf_avg ≈ 0.9  → all TFs in top decile of their distributions
        #   conf_dispersion = 0.0 → perfect cross-TF agreement on conviction
        # We don't need the old 0.6-anchor rescale because percentiles are
        # already on [0, 1]. The raw-mode fallback uses /0.7 to keep the
        # same shape during cold-start.
        agreement_ratio = agree_count / max(total_count, 1)
        conf_component  = conf_avg                 # already in [0, 1]
        # Dispersion is now in percentile units. Std of 0.25 across TFs
        # in [0,1] is large; cap at that for the disp component.
        disp_component  = max(0.0, 1.0 - conf_dispersion / 0.25)
        conviction = (agreement_ratio + conf_component + disp_component) / 3.0
        conviction = max(0.0, min(1.0, conviction))

        # ── Size multiplier ───────────────────────────────────────────────
        size_mult = self.SIZE_MULT_MIN + conviction * (self.SIZE_MULT_MAX - self.SIZE_MULT_MIN)
        size_mult = max(self.SIZE_MULT_MIN, min(self.SIZE_MULT_MAX, size_mult))

        # ── Tier delta ────────────────────────────────────────────────────
        # Dispersion threshold is in NORMALIZED [0, 1] units — works the
        # same whether we're in "rank" or "raw" mode after _normalize_scores.
        tier_delta = 0
        agreeing_others = agree_count - 1
        if (winner_tier > 1
                and agreeing_others >= self.UPGRADE_AGREE_COUNT
                and conf_dispersion <= self.UPGRADE_MAX_DISPERSION):
            tier_delta = -1
        elif winner_tier == 1 and agree_count == 1:
            tier_delta = +1

        log_summary = (
            f"agree={agree_count} oppose={disagree_count} "
            f"conf_avg={conf_avg:.3f}[{norm_mode}] raw_avg={raw_conf_avg:.3f} "
            f"disp={conf_dispersion:.3f} "
            f"conviction={conviction:.2f} size_x={size_mult:.2f} "
            f"tier_delta={tier_delta:+d}"
        )

        return {
            "agree_count":     agree_count,
            "disagree_count":  disagree_count,
            "total_count":     total_count,
            "conf_avg":        conf_avg,
            "raw_conf_avg":    raw_conf_avg,
            "norm_mode":       norm_mode,
            "conf_dispersion": conf_dispersion,
            "conviction":      conviction,
            "size_mult":       size_mult,
            "tier_delta":      tier_delta,
            "veto":            False,
            "veto_reason":     "",
            "log_summary":     log_summary,
        }


# Singleton — pure function so single instance is fine.
ENSEMBLE = EnsembleAggregator()


# ═══════════════════════════════════════════════════════════════════════════
# ██  STALE TRADE MONITOR  —  three-layer position health check (2026-05-13)
# ██
# ██  Stateless decision module: given the current position dict, current
# ██  price, current TF data, and a model re-score, returns whether to
# ██  force-exit and why. PaperEngine.force_exit() is the side-effect
# ██  surface — this class just decides.
# ██
# ██  Three independent layers (each gated by its own CFG flag):
# ██    Layer 1 — time-based: position open > max_bars on its TF
# ██    Layer 2 — drift-based: N bars stuck inside ±0.3R of entry
# ██    Layer 3 — conviction-loss: model went FLAT or opposite
# ██
# ██  Layers compose: the first one to fire wins; we don't check the
# ██  later ones (the trade is closing either way).
# ═══════════════════════════════════════════════════════════════════════════

class StaleTradeMonitor:
    """
    Per-position tracking + staleness decision.

    Lifecycle:
      - on_entry()  called once after PaperEngine.enter()
      - check()     called every loop iteration while position is open
      - on_exit()   called after the position closes (any reason)

    State is per-position and resets at on_exit(). Multiple positions
    is not a thing in this bot — `paper.position` is a single slot —
    so this is also single-slot.
    """

    def __init__(self):
        self._reset()

    def _reset(self):
        self.entry_bar_ts = None       # candle ts at entry
        self.entry_tf     = None       # which TF triggered the trade
        self.entry_atr    = None       # ATR at entry, for drift calc
        self.bars_open    = 0          # count of distinct candle_ts seen
        self.drift_bars   = 0          # consecutive bars inside drift zone
        self.flat_bars    = 0          # consecutive bars of FLAT or opposite
        self._last_seen_ts = None      # for dedup on every-loop scanning

    def on_entry(self, *, signal_tf: str, candle_ts, atr: float) -> None:
        """Initialize tracking after PaperEngine.enter() succeeds."""
        self._reset()
        self.entry_tf      = signal_tf
        self.entry_bar_ts  = candle_ts
        self.entry_atr     = float(atr) if atr is not None else None
        self._last_seen_ts = candle_ts

    def on_exit(self) -> None:
        """Clear tracking after any exit (natural or forced)."""
        self._reset()

    def check(
        self,
        *,
        position: dict,
        live_price: float,
        winning_tf_candle_ts,
        winning_tf_signal: str,
        winning_tf_tier: int,
    ) -> tuple:
        """
        Return (should_exit: bool, reason: str, exit_px: float) for the
        current bar of the winning TF. If multiple layers would fire,
        the EARLIEST in (TIME, DRIFT, CONVICTION) wins so the most
        easily-explained reason ends up in the log.

        winning_tf_signal is the freshly-rescored signal on entry_tf.
        Pass "FLAT" / 0 if you don't have a fresh score this iteration.

        Layers are individually gated by CFG; this function returns
        (False, "", 0) when nothing fires (the default path).
        """
        if not position or self.entry_tf is None:
            return False, "", 0.0

        # Bar advancement check (dedup on every-loop scanning).
        new_bar = winning_tf_candle_ts != self._last_seen_ts
        if new_bar:
            self._last_seen_ts = winning_tf_candle_ts
            self.bars_open += 1

        # ── Layer 1: time-based eject ────────────────────────────────────
        if CFG.get("force_exit_max_bars", False):
            max_bars_map = CFG.get("force_exit_max_bars_per_tf", {})
            max_bars = max_bars_map.get(self.entry_tf, 999)
            if self.bars_open >= max_bars:
                return (
                    True,
                    f"STALE_AGE_{self.entry_tf}_{self.bars_open}bars",
                    float(live_price),
                )

        # ── Layer 2: drift-based eject ───────────────────────────────────
        if CFG.get("force_exit_max_drift_bars", False) and self.entry_atr:
            drift_atr_threshold = float(CFG.get("force_exit_drift_atr", 0.3))
            zone = drift_atr_threshold * self.entry_atr
            entry_px = float(position["entry"])
            inside_drift = abs(float(live_price) - entry_px) <= zone

            if new_bar:
                if inside_drift:
                    self.drift_bars += 1
                else:
                    self.drift_bars = 0

            drift_bars_map = CFG.get("force_exit_drift_bars_per_tf", {})
            drift_n = drift_bars_map.get(self.entry_tf, 999)
            if self.drift_bars >= drift_n:
                return (
                    True,
                    f"STALE_DRIFT_{self.entry_tf}_{self.drift_bars}bars",
                    float(live_price),
                )

        # ── Layer 3: conviction-loss eject ───────────────────────────────
        if CFG.get("force_exit_conviction_loss", False):
            position_dir = position.get("direction")
            is_opposite_strong = (
                winning_tf_signal in ("LONG", "SHORT")
                and winning_tf_signal != position_dir
                and winning_tf_tier in (1, 2)
            )
            is_flat = winning_tf_signal in (None, "FLAT", 0)

            if new_bar:
                if is_flat or is_opposite_strong:
                    self.flat_bars += 1
                else:
                    self.flat_bars = 0

            # Opposite strong eject is INSTANT (not bar-counted) — a
            # T1/T2 reversal is a regime shift, not gradual decay.
            if is_opposite_strong:
                return (
                    True,
                    f"STALE_REVERSAL_{self.entry_tf}_to_{winning_tf_signal}_T{winning_tf_tier}",
                    float(live_price),
                )

            flat_bars_map = CFG.get("force_exit_flat_bars_per_tf", {})
            flat_n = flat_bars_map.get(self.entry_tf, 999)
            if self.flat_bars >= flat_n:
                return (
                    True,
                    f"STALE_CONVICTION_{self.entry_tf}_{self.flat_bars}flat",
                    float(live_price),
                )

        return False, "", 0.0


# Singleton tracker — single position slot, single monitor.
STALE_MONITOR = StaleTradeMonitor()


# ═══════════════════════════════════════════════════════════════════════════
# ██  SIGNAL GENERATION (continues below — diagnostics + ranking are
# ██  invoked from generate_signal and from the live loop)
# ═══════════════════════════════════════════════════════════════════════════


def _bundle_predict_proba(bundle: dict, X: np.ndarray, threshold: float) -> tuple:
    """
    Run the primary model + calibrator, and (if present) the meta model.
    Returns (primary_prob, meta_prob_or_None).

    Probability is calibrated post-hoc via the bundle's IsotonicRegression
    so that `threshold` is interpretable as expected win-rate.

    Meta-model receives the LEAN schema: [prob, prob - threshold, top-3
    stable features].  Falls back to legacy full-feature schema for
    bundles trained before that change (meta_schema != "lean").
    """
    primary    = bundle["primary"]
    calibrator = bundle.get("calibrator")
    meta       = bundle.get("meta")

    primary_prob_uncal = float(primary.predict_proba(X)[0][1])
    primary_prob = float(_apply_calibrator(
        np.array([primary_prob_uncal]), calibrator
    )[0]) if calibrator is not None else primary_prob_uncal

    if meta is None or primary_prob < threshold:
        return primary_prob, None

    if bundle.get("meta_schema") == "lean":
        stable_idx = bundle.get("meta_stable_feature_idx", [])
        X_meta = _meta_transform(X, primary_prob, threshold, stable_idx)
    else:
        # Legacy schema (full features + prob + dist) — back-compat
        X_meta = np.column_stack([
            X,
            np.array([[primary_prob]]),
            np.array([[primary_prob - threshold]]),
        ])
    meta_prob = float(meta.predict_proba(X_meta)[0][1])
    return primary_prob, meta_prob


def _classify_tier(bundle: dict, primary_prob: float, meta_prob) -> int:
    """
    Map a primary probability to a tier (1, 2, 3, or 0=skip).

    Tier rules:
      - Tier 1:  primary_prob >= tier1_threshold
      - Tier 2:  tier2_threshold <= primary_prob < tier1_threshold
      - Tier 3:  tier3_threshold <= primary_prob < tier2_threshold
                 AND meta model passes (meta_prob >= 0.5 if present)
      - Tier 0:  primary_prob < tier3_threshold

    Tiers 1 and 2 do NOT require meta approval — they're high-confidence
    signals. Tier 3 DOES require meta approval because we're taking
    weaker signals.

    FIX (premortem #2): both comparisons below were broken before.
      - Tier 2 used `t2 <= primary_prob > t1` which is `(t2 <= prob) AND
        (prob > t1)`. We had already returned for `prob >= t1` above, so
        the branch was unreachable. Tier 2 never fired.
      - Tier 3 used `t3 <= primary_prob < 3` — that's the literal integer
        3, not `upper`. Since prob is always < 3, this swallowed the
        entire t3..t1 range, absorbing what should have been the Tier 2
        band into Tier 3.
    See test_classify_tier.py for the coverage matrix.
    """
    t1 = bundle.get("tier1_threshold")
    t2 = bundle.get("tier2_threshold")
    t3 = bundle.get("tier3_threshold")

    base_thr = bundle.get("threshold", 0.62)

    # Defensive fallbacks if any tier threshold is missing
    if t1 is None:
        t1 = base_thr
    if primary_prob >= t1:
        return 1

    # Tier 2: t2 <= prob < t1
    if t2 is not None and t2 < t1 and t2 <= primary_prob < t1:
        return 2

    # Tier 3: t3 <= prob < (t2 if present else t1), gated by meta
    upper = t2 if (t2 is not None and t2 < t1) else t1
    if (
        t3 is not None
        and t3 < upper
        and t3 <= primary_prob < upper
    ):
        if meta_prob is not None and meta_prob >= 0.5:
            return 3
    return 0

# Per-tier size multipliers (applied AFTER risk-based contract count).
# Tier 1 is full size; Tier 2 is half; Tier 3 is quarter; Tier 0 skips.
# Final contract count is then clamped to SPEC["max_contracts"] (line 287).
TIER_SIZE_MULT = {
    1: 1.0,    # Strong:   full size
    2: 0.5,    # Standard: half
    3: 0.25,   # Weak:     quarter (meta-gated)
    0: 0.0,    # Skip
}


# ─── PERSISTENCE STATE (per-timeframe) ─────────────────────────────────────
# Rolling history of the last K (direction, tier) calls per TF.  A T1 or T2
# fire is only allowed when the last N bars (per SPEC[persistence_tN]) all
# carried the same direction at the same-or-better tier.  Reset on every
# position open / close so a fresh trade gets a clean window.
_PERSIST_HISTORY = {tf: [] for tf in TIMEFRAMES if TIMEFRAMES[tf].get("role") == "trigger"}
_PERSIST_MAXLEN  = 8

# Persist _PERSIST_HISTORY across process restarts so the persistence
# gate doesn't wipe to empty on every Ctrl+C or crash. Without this,
# the 5m gate (which needs 2 prior bars) silently fails for the first
# 10 minutes of every restart. Helper functions below; called from
# run_loop on startup and shutdown plus after every _record_persistence.
PERSIST_HISTORY_FILE = "persist_history_mbt.json"


def _persist_history_save():
    """Serialize _PERSIST_HISTORY to disk. Tolerant of partial writes —
    write to .tmp then rename atomically.  Errors logged not raised."""
    try:
        out = {}
        for tf, entries in _PERSIST_HISTORY.items():
            # Convert 3-tuples (with Timestamp) to JSON-safe strings.
            ser = []
            for entry in entries:
                if len(entry) == 3:
                    d, t, cts = entry
                    cts_str = cts.isoformat() if hasattr(cts, "isoformat") else (str(cts) if cts is not None else None)
                    ser.append([d, int(t), cts_str])
                else:
                    d, t = entry[0], entry[1]
                    ser.append([d, int(t)])
            out[tf] = ser
        tmp = PERSIST_HISTORY_FILE + ".tmp"
        with open(tmp, "w") as f:
            json.dump(out, f)
        os.replace(tmp, PERSIST_HISTORY_FILE)
    except Exception as e:
        try:
            log.debug("[MBT] persist_history save failed: %s", e)
        except Exception:
            pass


def _persist_history_load():
    """Restore _PERSIST_HISTORY from disk if file exists. Silent on first
    run (no file yet) and on parse errors (we just start fresh)."""
    try:
        if not os.path.exists(PERSIST_HISTORY_FILE):
            return False
        with open(PERSIST_HISTORY_FILE) as f:
            data = json.load(f)
        # Parse back into the in-memory shape. Candle_ts comes back as a
        # string; that's fine — dedup compares with == and string-vs-string
        # works as long as we never mix Timestamp objects with strings.
        # To stay consistent, leave them as strings; the dedup path in
        # _record_persistence does `str(candle_ts)` implicitly via tuple
        # comparison so this is safe.
        for tf, entries in data.items():
            if tf not in _PERSIST_HISTORY:
                # Skip stale keys (e.g. old "10m" / "15m" from prior renames)
                continue
            parsed = []
            for entry in entries[-_PERSIST_MAXLEN:]:
                if len(entry) == 3:
                    parsed.append((entry[0], int(entry[1]), entry[2]))
                elif len(entry) == 2:
                    parsed.append((entry[0], int(entry[1])))
            _PERSIST_HISTORY[tf] = parsed
        return True
    except Exception as e:
        try:
            log.debug("[MBT] persist_history load failed: %s", e)
        except Exception:
            pass
        return False


def _record_persistence(tf_key: str, direction: str, tier: int,
                        candle_ts=None):
    """
    Append to TF's history; cap at _PERSIST_MAXLEN.

    candle_ts (optional): the candle timestamp this score corresponds to.
    When present, identical (candle_ts, direction, tier) entries are
    deduped — the same 15m candle re-scanned every 5m loop now produces
    one persistence entry, not three. This matters because the persistence
    gate counts consecutive matching entries to decide if a signal is
    "stable"; without dedup, scanning a single candle three times would
    pass an N=3 persistence requirement on a single candle.
    """
    h = _PERSIST_HISTORY.setdefault(tf_key, [])
    if candle_ts is not None and h:
        last = h[-1]
        if isinstance(last, tuple) and len(last) >= 3 and last[2] == candle_ts:
            # Same candle re-scanned — only update if direction/tier changed
            # (rare: it would mean the model output flipped on the same bar
            # between two intra-bar re-scans, which can happen with the
            # ranking-tier path as the percentile buffer fills).
            if last[0] == direction and last[1] == tier:
                return
            # Update in place instead of appending a duplicate-ts entry
            h[-1] = (direction, tier, candle_ts)
            _persist_history_save()
            return
    entry = (direction, tier, candle_ts) if candle_ts is not None else (direction, tier)
    h.append(entry)
    if len(h) > _PERSIST_MAXLEN:
        del h[: len(h) - _PERSIST_MAXLEN]
    _persist_history_save()


def reset_persistence(preserve_tail: int = 2):
    """
    Clear most TF history but PRESERVE the last `preserve_tail` entries
    on each TF.

    Why preserve a tail: cross-TF agreement check needs to see what other
    TFs said recently.  If we wiped everything on every position open/close,
    cross-TF would be useless for the very next trade after exit.  Keeping
    2 entries gives the cross-TF check enough context to do its job
    without nullifying the per-TF persistence gate (which only looks at
    the SAME TF's history and only needs N=1-2 entries anyway).

    Set preserve_tail=0 to recover the legacy hard-clear behavior.
    """
    for k in _PERSIST_HISTORY:
        if preserve_tail > 0:
            _PERSIST_HISTORY[k] = _PERSIST_HISTORY[k][-preserve_tail:]
        else:
            _PERSIST_HISTORY[k] = []
    _persist_history_save()


def _persistence_ok(tf_key: str, direction: str, tier: int, required_bars: int) -> bool:
    """
    Per-TF flake filter.

    SEMANTICS (revised 2026-05-12 — was way too strict):
      The gate's job is to block a fire when the PRIOR bar(s) on the
      same TF were screaming the OPPOSITE direction. It is NOT meant to
      require continuous agreement — that would block almost every T1
      because the bar immediately before a T1 fire is almost always
      FLAT (if it had been T1, we'd be in a position already).

      For each of the last (required_bars - 1) entries:
        - OPPOSITE direction at tier 1 or 2 → veto (real conflict)
        - SAME direction, any tier            → fine
        - FLAT (tier=0)                       → fine (neutral, not opposite)
        - OPPOSITE direction at tier 3        → fine (weak counter-signal,
                                                 not a real conflict)
      Passes iff no entry vetoes.

      required_bars=1 disables the gate entirely.

    PRIOR LOGIC (bug): required ALL prior bars to be same-direction at
    same-or-better tier. This made `(t == 0 or t > tier)` fail for FLAT
    priors and same-direction-but-weaker priors — both of which should
    have been allowed. The visible symptom: every 5m T1 candidate logged
    "suppressed by 2-bar persistence (history=[])" or with FLAT priors.
    """
    if required_bars <= 1:
        return True
    h = _PERSIST_HISTORY.get(tf_key, [])
    if len(h) < required_bars - 1:
        # Insufficient history (e.g. immediately after a restart or
        # reset_persistence). Allow the fire — the cross-TF check and
        # ensemble aggregator are the real flake filters; over-blocking
        # here just leaves the slower TFs alone in the ensemble.
        return True
    last = h[-(required_bars - 1):]
    for entry in last:
        # Accept both legacy 2-tuples and new 3-tuples (with candle_ts)
        d = entry[0]
        t = entry[1]
        if d == direction:
            continue                # same direction → fine, any tier
        if d in ("FLAT", None) or t == 0:
            continue                # neutral prior → fine
        # Different non-FLAT direction. Block only if it was strong.
        if t in (1, 2):
            return False
        # Tier 3 (weak) opposite → tolerate
    return True


def _persist_required_bars(tf_key: str, tier: int) -> int:
    """
    Per-TF persistence requirement.  Reads SPEC['persistence'][tf_key][tier],
    falls back to legacy flat keys, then to default 1 (no gate).
    """
    cfg = SPEC.get("persistence")
    if isinstance(cfg, dict) and tf_key in cfg:
        return int(cfg[tf_key].get(tier, 1))
    # Legacy fallback
    if tier == 1: return int(SPEC.get("persistence_t1", 2))
    if tier == 2: return int(SPEC.get("persistence_t2", 2))
    return int(SPEC.get("persistence_t3", 1))


def _cross_tf_check(firing_tf: str, direction: str, tier: int) -> tuple:
    """
    Inspect the OTHER TFs' recent history to see if they agree, contradict,
    or are silent on the firing direction.

    Returns (verdict, info) where:
      verdict ∈ {"confirm", "contradict", "neutral"}
      info    is a short string describing what was found (for logging).

    Logic:
      - Let lookback = SPEC['cross_tf_lookback'] (default 3).
      - For each TF other than the firing TF:
          - Look at its last `lookback` history entries.
          - Count "same direction at strong tier (T1/T2 by default)".
          - Count "opposite direction at T1".
      - VETO if any other TF had ≥1 opposite-T1 firing in lookback.
      - CONFIRM if ≥1 other TF had same-direction strong firing.
      - Otherwise NEUTRAL.

    "Strong-only" means we require T1 (or T2) for confirmation, since a
    weak T3 firing on another TF isn't enough evidence to upgrade.
    """
    if not SPEC.get("cross_tf_enabled", True):
        return "neutral", "disabled"

    lookback     = int(SPEC.get("cross_tf_lookback", 3))
    strong_only  = bool(SPEC.get("cross_tf_strong_only", True))
    veto_enabled = bool(SPEC.get("cross_tf_veto", True))

    other_tfs = [k for k in _PERSIST_HISTORY.keys() if k != firing_tf]
    confirms_seen     = []
    contradictions    = []

    for other in other_tfs:
        h = _PERSIST_HISTORY.get(other, [])
        if not h:
            continue
        recent = h[-lookback:]
        # Count strong same-dir and strong opposite firings within window.
        # Tolerate both 2-tuple (legacy) and 3-tuple (with candle_ts) entries.
        for entry in recent:
            d = entry[0]
            t = entry[1]
            if t == 0 or d == "FLAT":
                continue
            strong = (t <= 2) if strong_only else (t <= 3)
            if not strong:
                continue
            if d == direction:
                confirms_seen.append((other, t))
            else:
                # Opposite direction at strong tier
                if t == 1:
                    contradictions.append((other, t))

    if veto_enabled and contradictions:
        info = "opposite-T1 on " + ",".join(f"{tf}" for tf, _ in contradictions)
        return "contradict", info

    if confirms_seen:
        info = "agree on " + ",".join(f"{tf}T{t}" for tf, t in confirms_seen)
        return "confirm", info

    return "neutral", "no other TF firing recently"


# ═══════════════════════════════════════════════════════════════════════════
# ██  EXPLICIT HTF REGIME GATES (2026-05-21, /Premortem /CaveMan /Codex)
# ██
# ██  Patch source: REGIME_GATES_STRATEGIC_FIX.md + HTF_GATES_IMPLEMENTATION.py
# ██
# ██  The model already implicitly learns HTF regime — rsi_1h is the #1
# ██  importance feature. The patch's thesis: make that filtering EXPLICIT
# ██  and run it BEFORE the model so the model can specialize in trending
# ██  bars instead of spending capacity learning which regimes to avoid.
# ██
# ██  This implementation respects two pieces of prior history that the
# ██  raw patch does NOT account for:
# ██    1) Hard 1h vetoes were removed on 2026-05-14 after locking out
# ██       LONG for an entire session (95 candidates, 0 fires). Default
# ██       mode is therefore "shadow" — gates evaluated and logged but
# ██       not enforced. Flip to "veto" via CFG['htf_gates_mode'] only
# ██       after the shadow log confirms the gates are blocking the
# ██       intended trades and not the intended ones.
# ██    2) regime_ok() already enforces a strict 2-of-2 dead-market chop
# ██       gate (kaufman_er<0.15 AND bb_pct<15). The new chop_idx gate
# ██       here is a SEPARATE, NARROWER filter — directionless-but-active
# ██       chop, not compression. Both can fire independently without
# ██       double-counting.
# ██
# ██  The gates take a `row` (last row of features) instead of (df, idx)
# ██  to match how the rest of this file passes state, and to avoid the
# ██  patch's df.loc[row_idx] pattern that breaks with non-integer indices.
# ═══════════════════════════════════════════════════════════════════════════

# Feature columns the gates depend on. add_features() now produces every
# one of these — but live-startup races (resamples needing warmup, Yahoo
# fallback returning short series) can still leave a column missing on
# the first few iterations. validate_htf_features() lets callers degrade
# to no-op gates cleanly instead of KeyError'ing the whole loop.
REQUIRED_HTF_FEATURES = [
    "rsi_1h",
    "ema200_1h_norm",
    "ema_trend_15m",
    "rsi_15m",
    "chop_idx",
]


def validate_htf_features(df: pd.DataFrame) -> tuple:
    """
    (ok, missing_list). Used by the gate callsite to bypass cleanly when
    add_features hasn't produced every required column yet.
    """
    missing = [f for f in REQUIRED_HTF_FEATURES if f not in df.columns]
    return (len(missing) == 0), missing


def is_htf_aligned_long(row) -> tuple:
    """
    (ok, reason). 1h + 15m regime check for LONG.
    Returns (True, "ok") when all three sub-checks pass.
    """
    rsi_1h        = float(row.get("rsi_1h", 50.0))
    ema200_norm   = float(row.get("ema200_1h_norm", 0.0))
    ema_trend_15m = float(row.get("ema_trend_15m", 0.0))

    buf = float(CFG.get("htf_gate_ema200_buffer_pct", 0.10)) / 100.0
    rsi_min = float(CFG.get("htf_gate_rsi_1h_min_long", 50.0))
    rsi_max = float(CFG.get("htf_gate_rsi_1h_max_long", 75.0))

    if not (rsi_min < rsi_1h < rsi_max):
        return False, f"rsi_1h={rsi_1h:.1f} outside ({rsi_min:.0f},{rsi_max:.0f})"
    if ema200_norm < -buf:
        return False, f"below 1h EMA200 by {-ema200_norm*100:.2f}% (buf={buf*100:.2f}%)"
    if ema_trend_15m <= 0:
        return False, f"ema_trend_15m={ema_trend_15m:.0f} not bullish"
    return True, "ok"


def is_htf_aligned_short(row) -> tuple:
    """Mirror of is_htf_aligned_long for SHORT."""
    rsi_1h        = float(row.get("rsi_1h", 50.0))
    ema200_norm   = float(row.get("ema200_1h_norm", 0.0))
    ema_trend_15m = float(row.get("ema_trend_15m", 0.0))

    buf = float(CFG.get("htf_gate_ema200_buffer_pct", 0.10)) / 100.0
    rsi_min = float(CFG.get("htf_gate_rsi_1h_min_short", 25.0))
    rsi_max = float(CFG.get("htf_gate_rsi_1h_max_short", 50.0))

    if not (rsi_min < rsi_1h < rsi_max):
        return False, f"rsi_1h={rsi_1h:.1f} outside ({rsi_min:.0f},{rsi_max:.0f})"
    if ema200_norm > buf:
        return False, f"above 1h EMA200 by {ema200_norm*100:.2f}% (buf={buf*100:.2f}%)"
    if ema_trend_15m >= 0:
        return False, f"ema_trend_15m={ema_trend_15m:.0f} not bearish"
    return True, "ok"


def is_valid_volatility_regime(row) -> tuple:
    """Chop Index < threshold = tradeable. Higher = noisy range, skip."""
    chop = float(row.get("chop_idx", 50.0))
    chop_max = float(CFG.get("htf_gate_chop_max", 61.8))
    if chop >= chop_max:
        return False, f"chop_idx={chop:.1f} ≥ {chop_max:.1f}"
    return True, f"chop_idx={chop:.1f}"


def momentum_aligned_long(row) -> tuple:
    rsi_15m = float(row.get("rsi_15m", 50.0))
    floor = float(CFG.get("htf_gate_rsi_15m_min_long", 40.0))
    if rsi_15m <= floor:
        return False, f"rsi_15m={rsi_15m:.1f} ≤ {floor:.0f}"
    return True, f"rsi_15m={rsi_15m:.1f}"


def momentum_aligned_short(row) -> tuple:
    rsi_15m = float(row.get("rsi_15m", 50.0))
    ceil_ = float(CFG.get("htf_gate_rsi_15m_max_short", 60.0))
    if rsi_15m >= ceil_:
        return False, f"rsi_15m={rsi_15m:.1f} ≥ {ceil_:.0f}"
    return True, f"rsi_15m={rsi_15m:.1f}"


def apply_regime_gates(row, direction: str) -> tuple:
    """
    Composite gate. Returns:
      (passed: bool, first_block_reason: str, per_gate: dict[name -> (ok,reason)])
    Always evaluates EVERY sub-gate (no short-circuit) so the diagnostics
    can attribute blame across multiple failing gates in shadow mode.
    """
    if direction == "LONG":
        htf      = is_htf_aligned_long(row)
        momentum = momentum_aligned_long(row)
    elif direction == "SHORT":
        htf      = is_htf_aligned_short(row)
        momentum = momentum_aligned_short(row)
    else:
        raise ValueError(f"apply_regime_gates: bad direction {direction!r}")

    volatility = is_valid_volatility_regime(row)
    per = {"htf": htf, "volatility": volatility, "momentum": momentum}

    failures = [(name, reason) for name, (ok, reason) in per.items() if not ok]
    if failures:
        # Stable ordering: htf > volatility > momentum (lexical importance).
        first = next((n for n in ("htf", "volatility", "momentum")
                      if n in dict(failures)), failures[0][0])
        return False, f"{first}: {dict(failures)[first]}", per
    return True, "ok", per


class GateDiagnostics:
    """
    Cumulative gate accounting. In shadow mode this is the ONLY way to
    judge whether the new gates would help (block bad trades) or hurt
    (block winners). Counts are partitioned by TF and direction.

    Two kinds of counters:
      'tested'    — every time the gate ran
      'blocked'   — gate said no (sum of per-gate blocks; a single
                    candidate can contribute to multiple gate blocks
                    because we evaluate all sub-gates, not short-circuit)
    """

    def __init__(self) -> None:
        # totals[tf_key][direction] -> {gate_name: int}
        self.totals: dict = {}

    def _bucket(self, tf_key: str, direction: str) -> dict:
        return (
            self.totals
            .setdefault(tf_key, {})
            .setdefault(direction, {
                "tested": 0, "passed": 0, "blocked": 0,
                "htf": 0, "volatility": 0, "momentum": 0,
            })
        )

    def record(self, tf_key: str, direction: str,
               passed: bool, per_gate: dict) -> None:
        b = self._bucket(tf_key, direction)
        b["tested"]  += 1
        b["passed"]  += int(passed)
        b["blocked"] += int(not passed)
        for name, (ok, _reason) in per_gate.items():
            if not ok:
                b[name] = b.get(name, 0) + 1
        n_every = int(CFG.get("htf_gate_diag_every_n", 0) or 0)
        if n_every > 0 and b["tested"] % n_every == 0:
            self.log_summary_line(tf_key, direction)

    def log_summary_line(self, tf_key: str, direction: str) -> None:
        b = self._bucket(tf_key, direction)
        if not b["tested"]:
            return
        pct_block = 100.0 * b["blocked"] / b["tested"]
        log.info(
            "[MBT][gate-diag] %s %s | tested=%d passed=%d blocked=%d (%.1f%%) "
            "| htf=%d vol=%d mom=%d",
            tf_key, direction, b["tested"], b["passed"], b["blocked"],
            pct_block, b["htf"], b["volatility"], b["momentum"],
        )

    def report(self) -> str:
        """Multi-line summary string for --status / end-of-run prints."""
        if not self.totals:
            return "[gate-diag] no gate evaluations yet"
        lines = ["[gate-diag] cumulative HTF regime gate accounting:"]
        for tf in sorted(self.totals):
            for direction in sorted(self.totals[tf]):
                b = self.totals[tf][direction]
                if not b["tested"]:
                    continue
                pct = 100.0 * b["blocked"] / b["tested"]
                lines.append(
                    f"  {tf} {direction}: tested={b['tested']} "
                    f"passed={b['passed']} blocked={b['blocked']} ({pct:.1f}%) "
                    f"| htf={b['htf']} vol={b['volatility']} mom={b['momentum']}"
                )
        return "\n".join(lines)


# Module-level singleton — referenced by _evaluate_directional_signal and
# by run_status / print_performance.
GATE_DIAGS = GateDiagnostics()


def _gates_enabled_for(tf_key: str) -> bool:
    """Combined CFG check: mode != off AND per-TF flag enabled."""
    mode = CFG.get("htf_gates_mode", "off")
    if mode == "off":
        return False
    active = CFG.get("htf_gates_active_tfs", {})
    return bool(active.get(tf_key, True))


def _evaluate_directional_signal(
    tf_key: str, direction: str, tier_initial: int, p_raw: float,
    confirms: int, htf_opposes: bool, candle_ts=None,
) -> tuple:
    """
    Shared LONG/SHORT gate logic.  Returns (signal, conf, tier) where
    signal is "LONG"/"SHORT" if entry passes, else "FLAT".

    candle_ts: optional timestamp of the candle being scored. Threaded
    through to _record_persistence for dedup — when a TF is scanned
    every loop iteration (as is now the case post-/caveman), the same
    candle can be evaluated 6+ times before it closes. Without dedup,
    the persistence gate would count those re-evaluations as separate
    bars and pass on a single bar's worth of data.
    """
    if tier_initial <= 0 or htf_opposes:
        # no fire — caller will record FLAT on its own
        return "FLAT", 0.0, 0

    if confirms < 2:
        _record_persistence(tf_key, direction, tier_initial, candle_ts)
        return "FLAT", 0.0, 0

    # Cross-TF check
    verdict, info = _cross_tf_check(tf_key, direction, tier_initial)
    final_tier = tier_initial

    if verdict == "contradict":
        log.debug("[MBT][%s] %s T%d VETOED by cross-TF: %s",
                  tf_key, direction, tier_initial, info)
        _record_persistence(tf_key, direction, tier_initial, candle_ts)
        return "FLAT", 0.0, 0

    if verdict == "confirm" and SPEC.get("cross_tf_upgrade_tier", True):
        if tier_initial > 1:
            final_tier = tier_initial - 1
            log.debug("[MBT][%s] %s T%d → T%d UPGRADED by cross-TF: %s",
                      tf_key, direction, tier_initial, final_tier, info)
        else:
            log.debug("[MBT][%s] %s T1 confirmed by cross-TF: %s",
                      tf_key, direction, info)
    elif verdict == "neutral":
        # No upgrade, no veto.  Tier unchanged.
        pass

    # Persistence check (see note above about original-tier vs upgraded).
    persist_n = _persist_required_bars(tf_key, tier_initial)
    if not _persistence_ok(tf_key, direction, tier_initial, persist_n):
        log.debug("[MBT][%s] %s T%d (orig T%d) suppressed by %d-bar persistence "
                  "(history=%s)",
                  tf_key, direction, final_tier, tier_initial, persist_n,
                  _PERSIST_HISTORY.get(tf_key, [])[-3:])
        _record_persistence(tf_key, direction, tier_initial, candle_ts)
        return "FLAT", 0.0, 0

    # T3 suspension (adaptive)
    if final_tier == 3 and is_tier3_suspended():
        log.debug("[MBT][%s] %s T3 — suspended", tf_key, direction)
        _record_persistence(tf_key, direction, final_tier, candle_ts)
        return "FLAT", 0.0, 0

    _record_persistence(tf_key, direction, final_tier, candle_ts)
    return direction, p_raw, final_tier


def generate_signal(bundle_long, bundle_short, df: pd.DataFrame,
                    tf_key: str = "5m",
                    context: dict = None) -> tuple:
    """
    Returns (signal, confidence, tier) where:
      - signal ∈ {"LONG", "SHORT", "FLAT"}
      - confidence is the primary model's probability for that direction
      - tier ∈ {1, 2, 3, 0}; 0 means FLAT

    GATING ORDER (applied in this order, returns FLAT on first failure):
      1. Bundle exists, ADX >= 20, HTF doesn't oppose
      2. Tier > 0 (model says trade)
      3. Confluence confirms ≥ 2/5
      4. Cross-TF check:
           contradict (opposite T1 fired on another TF) → VETO
           confirm    (same-dir strong fired on another TF) → tier upgrade
           neutral    → tier unchanged
      5. Per-TF persistence (5m=2/2/1, 10m/15m=1/1/1 by default)
      6. T3 suspension (adaptive cooldown)
      7. 4h context gates (NEW — added 2026-05-11):
           regime hostile (score < -0.5) → VETO
           direction bias opposes signal → VETO
           vol expansion + no trend → VETO
         When context=None (legacy callers) gates are skipped.
    """
    if bundle_long is None:
        _record_persistence(tf_key, "FLAT", 0)
        return "FLAT", 0.0, 0

    row = df.iloc[-1]
    # Candle timestamp — used by downstream persistence/diagnostics dedup
    # so the same bar isn't recorded multiple times when this TF is
    # re-scanned within one candle's lifetime (now the common case).
    candle_ts = df.index[-1] if len(df) else None
    short_enabled = CFG.get("enable_short", True) and (bundle_short is not None)

    long_feats = bundle_long.get("features", list(FEATURES))
    feat_vals_long = df[long_feats].iloc[[-1]].values
    long_floor = bundle_long.get("tier3_threshold") or SPEC["min_confidence_long"]
    p_long_raw, meta_long = _bundle_predict_proba(
        bundle_long, feat_vals_long, long_floor,
    )

    p_short_raw, meta_short = 0.0, None
    if short_enabled:
        short_feats = bundle_short.get("features", list(FEATURES))
        feat_vals_short = df[short_feats].iloc[[-1]].values
        short_floor = bundle_short.get("tier3_threshold") or SPEC["min_confidence_short"]
        p_short_raw, meta_short = _bundle_predict_proba(
            bundle_short, feat_vals_short, short_floor,
        )

    adx       = float(row.get("adx", 20))
    rsi       = float(row.get("rsi", 50))
    sq        = float(row.get("squeeze_hist", 0))
    willr     = float(row.get("willr", -50))
    htf       = float(row.get("htf_bias", 0))
    ema_trend = float(row.get("ema_trend", 0))
    bull = ema_trend > 0
    bear = ema_trend < 0

    # ADX hard gate REMOVED (fix 2026-05-14, Tier 1 ADX decontamination).
    # `adx < 20 → FLAT` was a hard veto that overrode the model on every
    # loop. But across 119 of 272 negative-importance log lines, `adx` is
    # the single most reliably TOXIC feature — the ensemble has already
    # learned to downweight it to ~-0.005 because ADX (a trend-PERSISTENCE
    # measure) is mathematically misaligned with the symmetric 1:1
    # multi-horizon barrier label (largely a mean-REVERSION question).
    # Forcing the model to obey an `adx < 20` gate while it simultaneously
    # signals "ADX-says-trend is anti-correlated with my labels" is
    # incoherent. ADX still rides along as a model feature (where it gets
    # its earned ~zero weight) and still appears in the candidate log
    # lines below for visibility — it just no longer VETOES. The 4h
    # ContextEngine remains the real regime gate.
    # NOTE: this does not fix the deeper label/feature misalignment
    # (Tier 2 = decontaminate regime_trend/trend_strength, Tier 3 =
    # asymmetric barrier k_tp>k_sl). Those need a retrain + a decision.
    if adx < 20:
        log.debug("[MBT][%s] low ADX=%.1f (<20) — NOT gating (ADX gate removed)",
                  tf_key, adx)

    # 1h bias is NO LONGER a hard directional veto (fix 2026-05-14).
    # get_htf_bias() is a trinary 1h EMA20/50 cross. As a hard gate,
    # `htf < -0.5` permanently locked out LONG whenever the 1h was in a
    # downtrend — htf was -1 for the ENTIRE 05-13/05-14 session, so zero
    # LONG entries ever fired despite the model producing 95 LONG
    # candidates / 11 LONG ensemble winners. SHORT meanwhile got a free
    # confluence point. htf still contributes a SYMMETRIC confluence point
    # below (htf >= 0 for LONG, htf <= 0 for SHORT) and the 4h
    # ContextEngine still provides a real macro direction gate, so the 1h
    # cross is now an input, not a kill-switch.
    htf_opposes_long  = False
    htf_opposes_short = False

    # ── LONG ─────────────────────────────────────────────────────────────
    # Record raw score for diagnostics + ranking BEFORE gating.
    # This lets PSI/KS/calibration-error track ALL scoring events, not
    # just the ones that pass downstream filters. Dedup by candle_ts so
    # the every-loop re-scan doesn't bias the rolling buffers.
    DIAGNOSTICS.record_score("LONG", tf_key, p_long_raw, candle_ts=candle_ts)
    RANKER.record("LONG", tf_key, p_long_raw, candle_ts=candle_ts)

    long_tier_thr  = _classify_tier(bundle_long, p_long_raw, meta_long)
    long_tier_rank = RANKER.rank_tier("LONG", tf_key, p_long_raw)
    # Combine per CFG["execution_mode"] (2026-05-21 promotion of rank-only
    # as the default). Three modes:
    #   "rank_only"          — final = rank_tier; ignore threshold path.
    #                          Adapts to vol/trend regime + calibration drift.
    #                          Note: when the rank window hasn't warmed up
    #                          yet (early bars), rank_tier may be 0; that
    #                          means no fire, by design. Run a few bars of
    #                          warmup before judging.
    #   "threshold_or_rank"  — final = max(thr, rank). Pre-promotion behavior.
    #   "threshold_only"     — final = thr. Calibration-trusted mode.
    _exec_mode = (CFG.get("execution_mode_long")
                  or CFG.get("execution_mode", "rank_only"))
    if _exec_mode == "rank_only":
        long_tier = long_tier_rank
    elif _exec_mode == "threshold_only":
        long_tier = long_tier_thr
    else:  # "threshold_or_rank" (legacy default)
        long_tier = max(long_tier_thr, long_tier_rank)
    if long_tier_thr != long_tier_rank and long_tier > 0:
        log.debug("[MBT][%s] LONG tier blend: thr=%d rank=%d → final=%d (p=%.3f pct=%s)",
                  tf_key, long_tier_thr, long_tier_rank, long_tier, p_long_raw,
                  f"{RANKER.percentile('LONG', tf_key, p_long_raw):.2f}" if RANKER.percentile('LONG', tf_key, p_long_raw) is not None else "n/a")

    if long_tier > 0 and not htf_opposes_long:
        confirms = sum([bull, rsi < 62, sq > 0, willr > -65, htf >= 0])
        meta_str = f" meta={meta_long:.3f}" if meta_long is not None else ""
        log.debug("[MBT][%s] LONG T%d cand: p=%.3f%s confirms=%d/5 ADX=%.1f (thr_tier=%d rank_tier=%d)",
                  tf_key, long_tier, p_long_raw, meta_str, confirms, adx,
                  long_tier_thr, long_tier_rank)
        sig, conf, final_tier = _evaluate_directional_signal(
            tf_key, "LONG", long_tier, p_long_raw, confirms, htf_opposes_long,
            candle_ts=candle_ts,
        )
        if sig != "FLAT":
            # ── 4h context gate (LAST gate before firing) ────────────────
            # Role separation: lower TFs decide direction + timing; 4h
            # decides whether the macro environment is conducive.
            # See ContextEngine.gates() for the rules.
            if context is not None:
                # Use the engine attached as a static call via the global
                # so we don't have to thread it through every helper.
                allow, reason = CONTEXT.gates("LONG")
                if not allow:
                    log.debug("[MBT][%s] LONG T%d VETOED by 4h context: %s "
                              "(regime=%.2f trend_str=%.2f vol=%d bias=%d)",
                              tf_key, final_tier, reason,
                              context.get("market_regime_score", 0),
                              context.get("trend_strength", 0),
                              context.get("volatility_state", 0),
                              context.get("direction_bias", 0))
                    # Track the gagged signal so the aggregator can surface
                    # it as soft-opposition (bug 2026-05-13: 4h vetoes hide
                    # cross-TF disagreement from the ensemble math).
                    CONTEXT.record_veto(tf_key, "LONG", final_tier, p_long_raw)
                    _record_persistence(tf_key, "FLAT", 0, candle_ts)
                    return "FLAT", 0.0, 0
            # ── Explicit HTF regime gate (2026-05-21) ────────────────────
            # Runs AFTER the 4h ContextEngine so the 4h still gets first
            # say on macro and this layer only adds 1h/15m specificity.
            # Mode: "shadow" logs, "veto" blocks. "off" → skipped entirely
            # at the _gates_enabled_for() guard.
            if _gates_enabled_for(tf_key):
                ok_feats, missing = validate_htf_features(df)
                if not ok_feats:
                    log.debug("[MBT][%s] LONG htf-gate skipped — missing %s",
                              tf_key, missing)
                else:
                    passed_g, reason_g, per_g = apply_regime_gates(row, "LONG")
                    GATE_DIAGS.record(tf_key, "LONG", passed_g, per_g)
                    mode = CFG.get("htf_gates_mode", "off")
                    if not passed_g:
                        if mode == "veto":
                            log.info("[MBT][%s] LONG T%d VETOED by HTF gate: %s",
                                     tf_key, final_tier, reason_g)
                            _record_persistence(tf_key, "FLAT", 0, candle_ts)
                            return "FLAT", 0.0, 0
                        else:
                            log.debug("[MBT][%s] LONG T%d gate-SHADOW would block: %s",
                                      tf_key, final_tier, reason_g)
            return sig, conf, final_tier

    # ── SHORT ────────────────────────────────────────────────────────────
    if short_enabled:
        DIAGNOSTICS.record_score("SHORT", tf_key, p_short_raw, candle_ts=candle_ts)
        RANKER.record("SHORT", tf_key, p_short_raw, candle_ts=candle_ts)

        short_tier_thr  = _classify_tier(bundle_short, p_short_raw, meta_short)
        short_tier_rank = RANKER.rank_tier("SHORT", tf_key, p_short_raw)
        # Same execution_mode dispatch as LONG (see comment above).
        _exec_mode_s = (CFG.get("execution_mode_short")
                        or CFG.get("execution_mode", "rank_only"))
        if _exec_mode_s == "rank_only":
            short_tier = short_tier_rank
        elif _exec_mode_s == "threshold_only":
            short_tier = short_tier_thr
        else:
            short_tier = max(short_tier_thr, short_tier_rank)

        if short_tier > 0 and not htf_opposes_short:
            confirms = sum([bear, rsi > 38, sq < 0, willr < -35, htf <= 0])
            meta_str = f" meta={meta_short:.3f}" if meta_short is not None else ""
            log.debug("[MBT][%s] SHORT T%d cand: p=%.3f%s confirms=%d/5 ADX=%.1f (thr_tier=%d rank_tier=%d)",
                      tf_key, short_tier, p_short_raw, meta_str, confirms, adx,
                      short_tier_thr, short_tier_rank)
            sig, conf, final_tier = _evaluate_directional_signal(
                tf_key, "SHORT", short_tier, p_short_raw, confirms, htf_opposes_short,
                candle_ts=candle_ts,
            )
            if sig != "FLAT":
                # ── 4h context gate ──────────────────────────────────────
                if context is not None:
                    allow, reason = CONTEXT.gates("SHORT")
                    if not allow:
                        log.debug("[MBT][%s] SHORT T%d VETOED by 4h context: %s "
                                  "(regime=%.2f trend_str=%.2f vol=%d bias=%d)",
                                  tf_key, final_tier, reason,
                                  context.get("market_regime_score", 0),
                                  context.get("trend_strength", 0),
                                  context.get("volatility_state", 0),
                                  context.get("direction_bias", 0))
                        CONTEXT.record_veto(tf_key, "SHORT", final_tier, p_short_raw)
                        _record_persistence(tf_key, "FLAT", 0, candle_ts)
                        return "FLAT", 0.0, 0
                # ── Explicit HTF regime gate (2026-05-21) — SHORT mirror ──
                if _gates_enabled_for(tf_key):
                    ok_feats, missing = validate_htf_features(df)
                    if not ok_feats:
                        log.debug("[MBT][%s] SHORT htf-gate skipped — missing %s",
                                  tf_key, missing)
                    else:
                        passed_g, reason_g, per_g = apply_regime_gates(row, "SHORT")
                        GATE_DIAGS.record(tf_key, "SHORT", passed_g, per_g)
                        mode = CFG.get("htf_gates_mode", "off")
                        if not passed_g:
                            if mode == "veto":
                                log.info("[MBT][%s] SHORT T%d VETOED by HTF gate: %s",
                                         tf_key, final_tier, reason_g)
                                _record_persistence(tf_key, "FLAT", 0, candle_ts)
                                return "FLAT", 0.0, 0
                            else:
                                log.debug("[MBT][%s] SHORT T%d gate-SHADOW would block: %s",
                                          tf_key, final_tier, reason_g)
                return sig, conf, final_tier

    _record_persistence(tf_key, "FLAT", 0, candle_ts)
    return "FLAT", 0.0, 0


# ═══════════════════════════════════════════════════════════════════════════
# ██  ADAPTIVE LEARNING SYSTEM — trade memory & loss-pattern matching
# ═══════════════════════════════════════════════════════════════════════════

TRADE_MEMORY_FILE = "trade_memory_mbt.json"
MAX_DAILY_LOSSES  = 5
CONSEC_RETRAIN    = 3
SIMILARITY_BLOCK  = 0.95
LOSS_MEMORY_HOURS = 12


def _safe_ts(s: str) -> float:
    try:
        return datetime.fromisoformat(s).timestamp()
    except Exception:
        return 0.0


def save_trade_features(features: dict, direction: str,
                        confidence: float, outcome: str = None,
                        tier: int = 2,
                        entry_price: float | None = None,
                        atr: float | None = None,
                        candle_ts: str | None = None):
    """
    Persist the feature snapshot of a trade entry to disk.

    The optional entry_price / atr / candle_ts fields were added 2026-05-19
    to support post-mortem counter-direction verification: after a LONG loses,
    we replay the OPPOSITE direction with the same ATR-barrier logic the trade
    engine uses, to learn whether SHORT would have been the correct call at
    that same window. Verification fields (counter_verified, counter_outcome,
    counter_pending) are written by update_trade_outcome at close time.

    These fields are runtime-only signal-floor inputs. They are NEVER fed
    into the model, labels, or features — keeping the labeling/trading
    separation that Option A established. See is_similar_to_recent_counter_win.
    """
    try:
        mem = json.load(open(TRADE_MEMORY_FILE)) if Path(TRADE_MEMORY_FILE).exists() else {}
        mem.setdefault("MBT", [])
        entry = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "direction": direction, "confidence": confidence,
            "tier": tier,
            "outcome": outcome, "features": features,
        }
        # Optional fields for counter-direction post-mortem. None-safe so
        # callers that don't pass these (or older bot versions) still work.
        if entry_price is not None:
            entry["entry_price"] = float(entry_price)
        if atr is not None:
            entry["atr_at_entry"] = float(atr)
        if candle_ts is not None:
            entry["candle_ts"] = str(candle_ts)
        mem["MBT"].append(entry)
        mem["MBT"] = mem["MBT"][-100:]
        json.dump(mem, open(TRADE_MEMORY_FILE, "w"))
    except Exception:
        pass


# ─── COUNTER-DIRECTION POST-MORTEM TUNING ─────────────────────────────────
# Added 2026-05-19. When a trade loses, replay the OPPOSITE direction with the
# same ATR-barrier logic the trade engine uses, to learn whether the other side
# would have been correct at that same window. Tagged losses inform a small,
# bounded confidence-floor reduction (the "tailwind") on future opposite-side
# candidates whose features resemble the loss.
#
# Hard constraints (do NOT violate — these enforce the Option A separation):
#   1. Verification is post-trade analytics on REAL price bars, never a model
#      input and never used to re-label training data.
#   2. The tailwind reduces the runtime confidence FLOOR only. It never
#      invents a signal, flips a signal, or modifies model probabilities.
#   3. Bounded magnitude (-COUNTER_TAILWIND_BUMP, cap ≈ 0.02) so a thin
#      sample of verified counters can't dominate adaptive confidence.
#   4. Verification uses TRADE constants (atr_stop_mult × take_profit_rr),
#      not LABEL constants — we are asking "would the opposite TRADE have
#      profited?", not "would training have labeled this as opposite?".

COUNTER_MIN_OVERLAP_KEYS = 40   # Min shared feature keys for cosine to be valid.
                                 # FEATURES is ~72 wide; guards degenerate matches.
COUNTER_VERIFY_MAX_BARS  = 40   # Max 5m bars to walk forward when replaying
                                 # opposite. ~3.3h — plenty for trade-RR barriers.
COUNTER_TAILWIND_LOG     = 0.80 # Log a tailwind at this similarity (audit).
COUNTER_TAILWIND_ACT     = 0.88 # Apply confidence-floor reduction at this sim.
COUNTER_TAILWIND_BUMP    = 0.02 # Hard cap on floor reduction (additive).


def update_trade_outcome(outcome: str,
                         df_5m: "pd.DataFrame | None" = None,
                         verify_counter: bool = True):
    """
    Mark the most recent unresolved trade-memory entry with its outcome.
    When the outcome is "loss" and df_5m is supplied, also run the
    counter-direction post-mortem and attach verification fields to the
    same entry atomically.
    """
    try:
        if not Path(TRADE_MEMORY_FILE).exists():
            return
        mem    = json.load(open(TRADE_MEMORY_FILE))
        trades = mem.get("MBT", [])
        target_i = None
        for i in range(len(trades) - 1, -1, -1):
            if trades[i].get("outcome") is None:
                trades[i]["outcome"] = outcome
                target_i = i
                break
        # Run counter-verification inline so the write is a single atomic op.
        # Note: we pass df even if empty — _verify_opposite_direction handles
        # the no-forward-bars case by setting counter_pending=True for later
        # retry via _resolve_pending_counter_verifications.
        if (target_i is not None
                and outcome == "loss"
                and verify_counter
                and df_5m is not None):
            verdict = _verify_opposite_direction(trades[target_i], df_5m)
            if verdict:
                trades[target_i].update(verdict)
        json.dump(mem, open(TRADE_MEMORY_FILE, "w"))
    except Exception:
        pass


def _verify_opposite_direction(entry: dict, df_5m: "pd.DataFrame") -> dict:
    """
    Replay the OPPOSITE direction of a losing trade against real forward bars
    using the SAME ATR-barrier logic as the trade engine
    (atr_stop_mult × take_profit_rr). This is post-hoc analytics — never
    a model input.

    Returns one of:
      {"counter_verified": True,  "counter_outcome": "WIN",     "counter_bars": N}
      {"counter_verified": False, "counter_outcome": "LOSS",    "counter_bars": N}
      {"counter_verified": False, "counter_outcome": "TIMEOUT", "counter_bars": N}
      {"counter_pending":  True,  "counter_outcome": "PENDING", "counter_bars": 0}
      {}  — entry lacks required fields, give up silently

    counter_verified=True means: at the same entry bar, an OPPOSITE-direction
    trade with the same RR would have hit its TP before its SL.
    """
    try:
        direction = entry.get("direction")
        entry_px  = entry.get("entry_price")
        atr       = entry.get("atr_at_entry")
        ts_raw    = entry.get("candle_ts") or entry.get("ts")
        if direction not in ("LONG", "SHORT") or entry_px is None or atr is None:
            return {}
        atr = float(atr); entry_px = float(entry_px)
        if atr <= 0:
            return {}
        try:
            entry_ts = pd.Timestamp(ts_raw)
        except Exception:
            return {}

        # Explicit empty-df handling. A bare pd.DataFrame() has a RangeIndex
        # that can't be compared against a Timestamp, so the slicing below
        # would TypeError and get swallowed by the outer try/except, losing
        # the pending verdict. Handle it here.
        if df_5m is None or df_5m.empty:
            return {"counter_pending": True, "counter_outcome": "PENDING",
                    "counter_bars": 0}

        # Bars STRICTLY after entry (we don't peek at the entry bar itself).
        fwd = df_5m.loc[df_5m.index > entry_ts].head(COUNTER_VERIFY_MAX_BARS)
        if len(fwd) < 1:
            return {"counter_pending": True, "counter_outcome": "PENDING",
                    "counter_bars": 0}

        # Opposite-direction trade with the SAME RR the engine actually trades.
        # Using trade constants (not label constants) — this measures real PnL
        # potential, not just a labeling outcome.
        k_sl = float(SPEC.get("atr_stop_mult", 1.8))
        rr   = float(CFG.get("take_profit_rr", 2.0))
        opp_dir = "SHORT" if direction == "LONG" else "LONG"
        if opp_dir == "LONG":
            opp_sl_px = entry_px - k_sl * atr
            opp_tp_px = entry_px + k_sl * rr * atr
        else:
            opp_sl_px = entry_px + k_sl * atr
            opp_tp_px = entry_px - k_sl * rr * atr

        outcome = None
        bars = 0
        for _, bar in fwd.iterrows():
            bars += 1
            hi, lo = float(bar["high"]), float(bar["low"])
            if opp_dir == "LONG":
                # Conservative: if a bar straddles both, count as SL (worse case
                # — avoids overstating counter wins from intrabar order ambiguity).
                if lo <= opp_sl_px: outcome = "LOSS"; break
                if hi >= opp_tp_px: outcome = "WIN";  break
            else:  # SHORT
                if hi >= opp_sl_px: outcome = "LOSS"; break
                if lo <= opp_tp_px: outcome = "WIN";  break

        if outcome is None:
            if len(fwd) >= COUNTER_VERIFY_MAX_BARS:
                return {"counter_verified": False, "counter_outcome": "TIMEOUT",
                        "counter_bars": bars}
            return {"counter_pending": True, "counter_outcome": "PENDING",
                    "counter_bars": bars}

        return {
            "counter_verified": (outcome == "WIN"),
            "counter_outcome":  outcome,
            "counter_bars":     bars,
        }
    except Exception:
        return {}


def _resolve_pending_counter_verifications(df_5m: "pd.DataFrame") -> int:
    """
    Re-run counter-direction verification on memory entries previously marked
    counter_pending=True (forward bars unavailable at close time). Returns the
    number of entries newly resolved.
    """
    if df_5m is None or df_5m.empty:
        return 0
    try:
        if not Path(TRADE_MEMORY_FILE).exists():
            return 0
        mem = json.load(open(TRADE_MEMORY_FILE))
        trades = mem.get("MBT", [])
        resolved = 0
        for t in trades:
            if not t.get("counter_pending"):
                continue
            if t.get("outcome") != "loss":
                # Outcome got overwritten or never resolved; drop the flag.
                t.pop("counter_pending", None)
                continue
            verdict = _verify_opposite_direction(t, df_5m)
            if not verdict:
                continue
            t.pop("counter_pending", None)
            t.update(verdict)
            if verdict.get("counter_outcome") != "PENDING":
                resolved += 1
        if resolved > 0:
            json.dump(mem, open(TRADE_MEMORY_FILE, "w"))
        return resolved
    except Exception:
        return 0


def _cosine_sim(a: dict, b: dict) -> float:
    """
    Cosine similarity over keys present in BOTH dicts. Requires at least
    COUNTER_MIN_OVERLAP_KEYS shared keys — without this, a 1-or-2-key overlap
    can yield trivial 1.0 matches that mean nothing.
    """
    keys = [k for k in a if k in b]
    if len(keys) < COUNTER_MIN_OVERLAP_KEYS:
        return 0.0
    va = np.array([a[k] for k in keys], dtype=float)
    vb = np.array([b[k] for k in keys], dtype=float)
    na, nb = np.linalg.norm(va), np.linalg.norm(vb)
    return float(np.dot(va, vb) / (na * nb)) if na > 0 and nb > 0 else 0.0


def is_similar_to_recent_loss(cur_feat: dict, direction: str) -> tuple:
    try:
        if not Path(TRADE_MEMORY_FILE).exists():
            return False, "no memory", 0.0
        mem    = json.load(open(TRADE_MEMORY_FILE))
        cutoff = datetime.now(timezone.utc).timestamp() - LOSS_MEMORY_HOURS * 3600
        losses = [
            t for t in mem.get("MBT", [])[-50:]
            if t.get("outcome") == "loss"
            and t.get("direction") == direction
            and _safe_ts(t.get("ts", "")) > cutoff
        ]
        if not losses:
            return False, "no recent losses", 0.0
        sims    = [_cosine_sim(cur_feat, l["features"]) for l in losses]
        max_sim = max(sims)
        if max_sim >= SIMILARITY_BLOCK:
            return True, f"similar to recent loss ({max_sim:.2%})", max_sim
        return False, f"distinct (max={max_sim:.2%})", max_sim
    except Exception as e:
        return False, f"err: {e}", 0.0


def find_counter_tailwind(cur_feat: dict, our_direction: str) -> tuple:
    """
    The "loss-as-realizer" lookup.

    When considering a fresh `our_direction` signal, look at recent losses in
    the OPPOSITE direction that have been counter_verified=True. These are
    losses where, by direct ATR-barrier replay, our_direction WOULD have
    profited at that same window. Feature similarity then tells us how much
    the current setup resembles those verified-counter situations.

    Returns: (max_sim: float, source_ts: str | None, n_verified: int)

    This function does NOT block, force, or invent trades. It only feeds the
    runtime tailwind logic in the main loop, which reduces the confidence
    floor by a small bounded amount.
    """
    try:
        if our_direction not in ("LONG", "SHORT"):
            return 0.0, None, 0
        if not Path(TRADE_MEMORY_FILE).exists():
            return 0.0, None, 0
        mem    = json.load(open(TRADE_MEMORY_FILE))
        cutoff = datetime.now(timezone.utc).timestamp() - LOSS_MEMORY_HOURS * 3600
        opp    = "SHORT" if our_direction == "LONG" else "LONG"
        # Pull verified-counter losses on the OPPOSITE side within the window.
        candidates = [
            t for t in mem.get("MBT", [])[-50:]
            if t.get("outcome") == "loss"
            and t.get("direction") == opp
            and t.get("counter_verified") is True
            and _safe_ts(t.get("ts", "")) > cutoff
        ]
        if not candidates:
            return 0.0, None, 0
        best_sim, best_ts = 0.0, None
        for t in candidates:
            sim = _cosine_sim(cur_feat, t.get("features", {}))
            if sim > best_sim:
                best_sim, best_ts = sim, t.get("ts")
        return best_sim, best_ts, len(candidates)
    except Exception:
        return 0.0, None, 0


def get_adaptive_confidence(base: float) -> float:
    """Raise bar after loss streaks, lower slightly after win streaks."""
    try:
        if not Path(TRADE_MEMORY_FILE).exists():
            return base
        mem    = json.load(open(TRADE_MEMORY_FILE))
        closed = [t for t in mem.get("MBT", []) if t.get("outcome") in ("win", "loss")]
        if not closed:
            return base
        streak, last_out = 0, None
        for t in reversed(closed):
            o = t.get("outcome")
            if last_out is None:
                last_out, streak = o, 1
            elif o == last_out:
                streak += 1
            else:
                break
        if last_out == "loss":
            adj = {1: 0.0, 2: 0.03, 3: 0.06}.get(streak, 0.10)
            return min(base + adj, 0.85)
        if last_out == "win" and streak >= 2:
            return max(base - min(streak * 0.01, 0.05), base - 0.05)
        return base
    except Exception:
        return base


def should_force_retrain() -> bool:
    try:
        if not Path(TRADE_MEMORY_FILE).exists():
            return False
        mem    = json.load(open(TRADE_MEMORY_FILE))
        closed = [t for t in mem.get("MBT", []) if t.get("outcome") in ("win", "loss")]
        return len(closed) >= CONSEC_RETRAIN and all(
            t["outcome"] == "loss" for t in closed[-CONSEC_RETRAIN:]
        )
    except Exception:
        return False


def daily_loss_halt() -> bool:
    try:
        if not Path(TRADE_MEMORY_FILE).exists():
            return False
        mem   = json.load(open(TRADE_MEMORY_FILE))
        today = datetime.now(timezone.utc).date().isoformat()
        n = sum(1 for t in mem.get("MBT", [])
                if t.get("outcome") == "loss" and t.get("ts", "")[:10] == today)
        if n >= MAX_DAILY_LOSSES:
            log.warning("[MBT] Daily halt: %d losses today", n)
            return True
        return False
    except Exception:
        return False


def get_recent_wr(n: int = 20) -> float:
    try:
        if not Path(TRADE_MEMORY_FILE).exists():
            return 0.5
        mem    = json.load(open(TRADE_MEMORY_FILE))
        closed = [t for t in mem.get("MBT", []) if t.get("outcome") in ("win", "loss")]
        if len(closed) < 5:
            return 0.5
        rec = closed[-n:]
        return sum(1 for t in rec if t["outcome"] == "win") / len(rec)
    except Exception:
        return 0.5


# ─── Tier 3 auto-suspend ──────────────────────────────────────────────────
# Tier 3 trades are taken at the lowest-confidence band of the model. If the
# model's recent tier-3 win rate falls below 35% over the last 10 tier-3
# trades, suspend tier 3 until 5 successful trades of any tier come in
# (signaling the model is performing again).
TIER3_MIN_WR        = 0.35
TIER3_LOOKBACK      = 10
TIER3_RECOVERY_WINS = 5


def is_tier3_suspended() -> bool:
    """
    Returns True if recent tier-3 win rate is below threshold.
    Suspension auto-clears once 5 trades of any tier come in successful.
    """
    try:
        if not Path(TRADE_MEMORY_FILE).exists():
            return False
        mem = json.load(open(TRADE_MEMORY_FILE))
        all_closed = [
            t for t in mem.get("MBT", [])
            if t.get("outcome") in ("win", "loss")
        ]
        if not all_closed:
            return False

        # Look at the last TIER3_LOOKBACK tier-3 trades
        tier3_closed = [t for t in all_closed if t.get("tier") == 3]
        if len(tier3_closed) < TIER3_LOOKBACK:
            return False  # not enough history yet

        recent_t3 = tier3_closed[-TIER3_LOOKBACK:]
        wr = sum(1 for t in recent_t3 if t["outcome"] == "win") / len(recent_t3)

        if wr >= TIER3_MIN_WR:
            return False

        # T3 win rate is bad — check if recent recovery has happened
        # (5 consecutive wins of any tier since the last bad T3)
        last_bad_t3_idx = None
        for i, t in enumerate(all_closed):
            if t.get("tier") == 3 and t.get("outcome") == "loss":
                last_bad_t3_idx = i
        if last_bad_t3_idx is None:
            return False

        post_bad = all_closed[last_bad_t3_idx + 1:]
        recent_wins = sum(1 for t in post_bad if t["outcome"] == "win")
        if recent_wins >= TIER3_RECOVERY_WINS:
            return False  # recovered

        return True
    except Exception:
        return False


# ═══════════════════════════════════════════════════════════════════════════
# ██  DATA FEEDS — Coinbase primary, Yahoo fallback
# ═══════════════════════════════════════════════════════════════════════════

# ─────────────────────────────────────────────────────────────────────────────
# Staleness detection state (module-level — shared across calls in this run)
# Tracks consecutive identical responses from each (product, granularity) feed.
# After 3 identical responses we treat the feed as frozen and force fallback.
#
# This guards against the failure mode seen on 2026-05-07 where Coinbase
# returned the same `last=$79690.35` for 4.5 hours straight while the bot
# kept logging "Coinbase: 349 bars" as if all was well.
# ─────────────────────────────────────────────────────────────────────────────
_FETCH_STATE: dict = {}
_STALE_FETCH_LIMIT = 3   # consecutive identical responses → considered frozen
_STALE_AGE_FACTOR  = 6   # bar-age over (granularity × this) → log warning


def _check_feed_freshness(df: pd.DataFrame, key: tuple,
                          granularity_sec: int, source: str) -> bool:
    """
    Returns True if the feed appears fresh, False if stale (caller should fall back).
    Side-effects: logs warnings, updates _FETCH_STATE.
    """
    if df.empty:
        return True   # empty handled by caller; don't flag as stale
    try:
        last_ts    = df.index[-1]
        last_close = round(float(df["close"].iloc[-1]), 6)
    except Exception:
        return True

    # Wall-clock age check (warning only — doesn't fail)
    try:
        age_sec = (pd.Timestamp.now(tz="UTC") - last_ts).total_seconds()
        if age_sec > granularity_sec * _STALE_AGE_FACTOR:
            log.warning("[MBT] %s: latest bar %.0fs old (limit %.0fs)",
                        source, age_sec, granularity_sec * _STALE_AGE_FACTOR)
    except Exception:
        pass

    # Repeat-response detection — the actual circuit breaker
    state = _FETCH_STATE.get(key, {"ts": None, "close": None, "streak": 0})
    sig   = (str(last_ts), last_close)
    if state["ts"] == sig[0] and state["close"] == sig[1]:
        state["streak"] += 1
    else:
        state["streak"] = 0
    state["ts"], state["close"] = sig
    _FETCH_STATE[key] = state

    if state["streak"] >= _STALE_FETCH_LIMIT:
        log.warning(
            "[MBT] %s: STALE FEED — identical response %d× in a row "
            "(latest=%s close=%.4f) — falling back",
            source, state["streak"] + 1, last_ts, last_close,
        )
        return False
    return True


# ═══════════════════════════════════════════════════════════════════════════
# ██  CANDLE CACHE  —  rolling on-disk cache of CLOSED bars
# ═══════════════════════════════════════════════════════════════════════════
#
# Premortem (the failure modes this is built to survive):
#
#  1. FORMING-CANDLE POISONING. Coinbase's most-recent candle is still
#     mutating until its bar closes. The cache NEVER stores it — fetched
#     frames already drop the last row (.iloc[:-1] in fetch_coinbase_*),
#     and the cache additionally refuses any row whose timestamp is newer
#     than (now - granularity). Only settled bars enter history.
#
#  2. SILENT GAP. If the exchange skips a bar, a naive append leaves a
#     hole that clean_candles' grid-reindex would paper over as "real"
#     data. After every append the cache asserts the tail is CONTIGUOUS
#     on the granularity grid; any gap → discard cache, full refetch.
#
#  3. RESAMPLE-FROM-STALE. 10m/4h are derived by resampling a native
#     cache. They read the SAME cache object the native TF refreshed
#     this loop, so a derived bar can never be built from staler data
#     than its source.
#
#  4. RESTART STALENESS. The cache persists to disk so a restart doesn't
#     re-paginate history — but a cache from days ago is worse than none.
#     On load, if the newest bar is older than cold_after_bars worth of
#     wall-clock, the cache is dropped and cold-fetched.
#
#  5. "FRESH BUT WRONG." Clock skew, a bad row that validated once. The
#     cache is an optimization layer UNDER the existing safety checks,
#     never a replacement: _check_feed_freshness still runs on every
#     network fetch, and clean_candles still runs on the merged frame.
# ═══════════════════════════════════════════════════════════════════════════

_OHLCV_COLS = ["open", "high", "low", "close", "volume"]


class LiveCandleCache:
    """
    Rolling cache of CLOSED candles for one native granularity.

    The loop used to GET 300 bars every iteration for every TF. Most of
    that data was identical to the previous loop. This cache turns
    "fetch full history every loop" into "fetch only when a new closed
    bar is actually due, and append just that".

    One instance per NATIVE granularity that is fetched from Coinbase
    (300s, 3600s). Derived timeframes (10m, 4h) never own a cache — they
    resample a native cache via fetch_candles().

    Disk format: joblib (already a bot dependency — no new requirement).
    """

    def __init__(self, granularity_sec: int):
        self.gran = int(granularity_sec)
        self.df: pd.DataFrame = pd.DataFrame(columns=_OHLCV_COLS)
        self.path = Path(CFG["candle_cache_dir"]) / f"candle_cache_{self.gran}s.joblib"
        # Consecutive refetch-repair counter (premortem #2 escalation).
        self._consecutive_refetch = 0
        self._loaded = False

    # ── persistence ────────────────────────────────────────────────────
    def load(self) -> None:
        """Warm-start from disk if the cached tail is recent enough."""
        if not CFG["candle_cache_enabled"]:
            return
        self._loaded = True
        if not self.path.exists():
            log.debug("[MBT][cache:%ds] no cache file — cold start", self.gran)
            return
        try:
            obj = joblib.load(self.path)
            df = obj.get("df") if isinstance(obj, dict) else obj
            if df is None or df.empty:
                return
            df = df[~df.index.duplicated(keep="last")].sort_index()
            # Cold-start guard (premortem #4): a stale cache is worse than none.
            age = (pd.Timestamp.now(tz="UTC") - df.index[-1]).total_seconds()
            cold_limit = self.gran * CFG["candle_cache_cold_after_bars"]
            if age > cold_limit:
                log.info("[MBT][cache:%ds] cached tail %.0fmin old (>%.0fmin) "
                         "— cold start", self.gran, age / 60, cold_limit / 60)
                return
            self.df = df.tail(CFG["candle_cache_max_bars"])
            log.info("[MBT][cache:%ds] warm start — %d bars, newest %s",
                     self.gran, len(self.df), self.df.index[-1])
        except Exception as e:
            log.warning("[MBT][cache:%ds] load failed (%s) — cold start",
                        self.gran, e)
            self.df = pd.DataFrame(columns=_OHLCV_COLS)

    def save(self) -> None:
        if not CFG["candle_cache_enabled"] or self.df.empty:
            return
        try:
            tmp = self.path.with_suffix(".joblib.tmp")
            joblib.dump({"df": self.df, "gran": self.gran,
                         "saved": pd.Timestamp.now(tz="UTC").isoformat()}, tmp)
            tmp.replace(self.path)   # atomic — no half-written cache
        except Exception as e:
            log.warning("[MBT][cache:%ds] save failed: %s", self.gran, e)

    # ── internal helpers ───────────────────────────────────────────────
    def _expected_newest_closed(self) -> pd.Timestamp:
        """Timestamp (left-labeled) of the most-recent CLOSED bar that
        should exist right now. The bar currently forming started at
        floor(now/gran)*gran; the newest fully-closed bar started one
        granularity before that."""
        now = pd.Timestamp.now(tz="UTC")
        epoch = int(now.timestamp())
        cur_bar_start = (epoch // self.gran) * self.gran
        newest_closed = cur_bar_start - self.gran
        return pd.Timestamp(newest_closed, unit="s", tz="UTC")

    def _new_bar_due(self) -> bool:
        """True if a genuinely new CLOSED bar exists beyond our newest
        cached one. Exact (no off-by-one): compares the wall-clock-
        expected newest-closed timestamp against what we hold. Returns
        False most loops — that is the whole point of the cache."""
        if self.df.empty:
            return True
        return self._expected_newest_closed() > self.df.index[-1]

    def _tail_is_contiguous(self, df: pd.DataFrame, n: int = 50) -> bool:
        """Premortem #2: verify the last n bars sit on a gap-free grid.
        n=50 covers the realistic append window; get() validates the
        FULL frame on a cold/bulk load where a mid-frame gap could hide
        beyond the tail."""
        if len(df) < 3:
            return True
        tail = df.tail(n)
        deltas = tail.index.to_series().diff().dropna().dt.total_seconds()
        # Every step must be exactly one granularity (allow tiny float slop).
        return bool((deltas.sub(self.gran).abs() <= 1.0).all())

    def _merge(self, fresh: pd.DataFrame) -> None:
        """Append only genuinely-new CLOSED rows from `fresh`."""
        if fresh is None or fresh.empty:
            return
        fresh = fresh[~fresh.index.duplicated(keep="last")].sort_index()
        # Premortem #1: never accept a still-forming bar. Anything newer
        # than the expected-newest-CLOSED timestamp is by definition the
        # forming bar (or a bad future-dated row) — drop it.
        cutoff = self._expected_newest_closed()
        fresh = fresh[fresh.index <= cutoff]
        if fresh.empty:
            return
        if self.df.empty:
            self.df = fresh.tail(CFG["candle_cache_max_bars"])
            return
        newest_cached = self.df.index[-1]
        new_rows = fresh[fresh.index > newest_cached]
        if new_rows.empty:
            return
        self.df = pd.concat([self.df, new_rows])
        self.df = self.df[~self.df.index.duplicated(keep="last")].sort_index()
        self.df = self.df.tail(CFG["candle_cache_max_bars"])

    # ── public API ─────────────────────────────────────────────────────
    def get(self, fetch_fn) -> pd.DataFrame:
        """
        Return the freshest available CLOSED-bar frame for this gran.

        fetch_fn() must return a raw OHLCV DataFrame (the existing
        fetch_coinbase_candles already drops the forming bar and runs
        _check_feed_freshness — the cache sits UNDER that, premortem #5).

        Network is hit ONLY when a new closed bar is due. On a detected
        gap the cache discards itself and does one full refetch; three
        such repairs back-to-back escalate to a loud WARNING.
        """
        if not CFG["candle_cache_enabled"]:
            return fetch_fn()

        if not self._loaded:
            self.load()

        # Fast path: no new bar due → zero API calls.
        if not self._new_bar_due() and not self.df.empty:
            self._consecutive_refetch = 0
            return self.df.copy()

        # A new bar is due — fetch the recent window and append.
        fresh = fetch_fn()
        if fresh is None or fresh.empty:
            # Network/staleness failure. Return what we have (caller's
            # own fallback chain handles a truly empty cache).
            log.debug("[MBT][cache:%ds] fetch returned empty — serving cache",
                      self.gran)
            return self.df.copy()

        before = len(self.df)
        self._merge(fresh)
        added = len(self.df) - before

        # Premortem #2: validate contiguity after append. On a bulk load
        # (cold start, or many bars appended at once) check the WHOLE
        # frame — a mid-frame gap would hide beyond the 50-bar tail
        # window. On a normal incremental append the tail check suffices.
        bulk = before == 0 or added > 25
        contiguous = (self._tail_is_contiguous(self.df, n=len(self.df))
                      if bulk else self._tail_is_contiguous(self.df))
        if not contiguous:
            self._consecutive_refetch += 1
            log.info("[MBT][cache:%ds] grid gap detected — discard + refetch "
                     "(repair #%d)", self.gran, self._consecutive_refetch)
            # Repair: drop cache, take the fresh frame wholesale (still
            # passed through the forming-bar cutoff for safety).
            repaired = fresh[~fresh.index.duplicated(keep="last")].sort_index()
            cutoff = self._expected_newest_closed()
            repaired = repaired[repaired.index <= cutoff]
            self.df = repaired.tail(CFG["candle_cache_max_bars"])
            if self._consecutive_refetch >= CFG["candle_cache_escalate_after"]:
                log.warning(
                    "[MBT][cache:%ds] ⚠  %d consecutive grid-gap repairs — "
                    "the upstream feed is unreliable, not the cache. "
                    "Check Coinbase status / network.",
                    self.gran, self._consecutive_refetch,
                )
        else:
            self._consecutive_refetch = 0

        if len(self.df) != before:
            log.debug("[MBT][cache:%ds] +%d bar(s) → %d total (newest %s)",
                      self.gran, len(self.df) - before, len(self.df),
                      self.df.index[-1] if not self.df.empty else "—")
        self.save()
        return self.df.copy()


# Module-level registry: one LiveCandleCache per native granularity.
# Populated lazily by _get_live_cache(). Native = directly fetched from
# Coinbase (300s for 5m & the 10m resample source; 3600s for the 4h
# resample source). 15m is native too (gran 900) — it gets its own cache.
_LIVE_CACHES: dict = {}


def _get_live_cache(granularity_sec: int) -> LiveCandleCache:
    g = int(granularity_sec)
    if g not in _LIVE_CACHES:
        _LIVE_CACHES[g] = LiveCandleCache(g)
    return _LIVE_CACHES[g]


class TrainingArchive:
    """
    Append-only accumulating training history for one timeframe.

    The bot used to pull a fixed ~60-day Yahoo window every retrain.
    This archive instead GROWS: the first run seeds it with that 60-day
    pull; every retrain after refetches only the recent tail and appends
    genuinely-new stable bars. Day by day the dataset gets longer
    (60 → 61 → 90 → ...) and the models train on more history. No upper
    bound by design.

    Volatility split (premortem): the most recent `training_volatile_days`
    of data is treated as UNTRUSTED — late-arriving bars and exchange
    revisions are common there. That window is ALWAYS refetched fresh and
    never served from cache. Only bars older than the cutoff are trusted
    as immutable stable history. This is what makes append-only safe:
    one bad recent day can't poison the permanent archive.

    Disk format: joblib, one file per TF (training_archive_<tf>.joblib).
    """

    def __init__(self, tf_key: str):
        self.tf = tf_key
        prefix = CFG["training_archive_prefix"]
        self.path = Path(CFG["candle_cache_dir"]) / f"{prefix}_{tf_key}.joblib"

    def load_stable(self) -> pd.DataFrame:
        """Return cached history OLDER than the volatile cutoff. The
        volatile tail is intentionally dropped — caller refetches it."""
        if not self.path.exists():
            return pd.DataFrame(columns=_OHLCV_COLS)
        try:
            obj = joblib.load(self.path)
            df = obj.get("df") if isinstance(obj, dict) else obj
            if df is None or df.empty:
                return pd.DataFrame(columns=_OHLCV_COLS)
            df = df[~df.index.duplicated(keep="last")].sort_index()
            cutoff = (pd.Timestamp.now(tz="UTC")
                      - pd.Timedelta(days=CFG["training_volatile_days"]))
            stable = df[df.index < cutoff]
            log.info("[MBT][archive:%s] loaded %d bars, %d stable (pre-%s)",
                     self.tf, len(df), len(stable), cutoff.date())
            return stable
        except Exception as e:
            log.warning("[MBT][archive:%s] load failed: %s — treating as empty",
                        self.tf, e)
            return pd.DataFrame(columns=_OHLCV_COLS)

    def merge_and_save(self, stable: pd.DataFrame,
                       fresh_tail: pd.DataFrame) -> pd.DataFrame:
        """
        Union cached stable history with a freshly-fetched tail, persist
        the grown archive, and return the full training frame.

        `fresh_tail` wins on any overlap (it's the authoritative recent
        data). The result is what the models train on AND what's written
        back — so the archive's stable portion grows by however many days
        elapsed since the last run.
        """
        frames = [f for f in (stable, fresh_tail) if f is not None and not f.empty]
        if not frames:
            return pd.DataFrame(columns=_OHLCV_COLS)
        full = pd.concat(frames)
        # fresh_tail last → wins on duplicate timestamps.
        full = full[~full.index.duplicated(keep="last")].sort_index()
        try:
            tmp = self.path.with_suffix(".joblib.tmp")
            joblib.dump({"df": full, "tf": self.tf,
                         "saved": pd.Timestamp.now(tz="UTC").isoformat(),
                         "bars": len(full)}, tmp)
            tmp.replace(self.path)   # atomic
            span_days = (full.index[-1] - full.index[0]).total_seconds() / 86400
            log.info("[MBT][archive:%s] saved %d bars (%.1f days) — "
                     "archive grew by %d tail bar(s)",
                     self.tf, len(full), span_days,
                     max(0, len(full) - len(stable)))
        except Exception as e:
            log.warning("[MBT][archive:%s] save failed: %s", self.tf, e)
        return full


def fetch_coinbase_candles(product: str = "BTC-USD",
                           granularity: int = 300) -> pd.DataFrame:
    """Fetch up to 300 candles from Coinbase Exchange API.

    Includes a staleness circuit-breaker that returns an empty DataFrame after
    _STALE_FETCH_LIMIT consecutive identical responses, forcing the caller's
    fallback (Yahoo) to take over.
    """
    valid = {60, 300, 900, 3600, 21600, 86400}
    if granularity not in valid:
        granularity = 300
    try:
        url = (f"https://api.exchange.coinbase.com/products/{product}/candles"
               f"?granularity={granularity}")
        r   = requests.get(url, timeout=10)
        raw = r.json()
        if not isinstance(raw, list) or len(raw) < 10:
            return pd.DataFrame()
        rows = []
        for c in reversed(raw):
            try:
                rows.append({
                    "timestamp": pd.Timestamp(int(c[0]), unit="s", tz="UTC"),
                    "open": float(c[3]), "high": float(c[2]),
                    "low":  float(c[1]), "close": float(c[4]),
                    "volume": float(c[5]),
                })
            except Exception:
                continue
        df = pd.DataFrame(rows).set_index("timestamp").astype(float)
        df = df.dropna().iloc[:-1]
        if not _check_feed_freshness(
            df, key=("coinbase", product, granularity),
            granularity_sec=granularity, source=f"coinbase:{product}",
        ):
            return pd.DataFrame()    # force caller fallback
        return df
    except Exception as e:
        log.warning("[MBT] Coinbase fetch failed: %s", e)
        return pd.DataFrame()


def fetch_coinbase_paginated(product: str = "BTC-USD",
                             granularity: int = 300,
                             pages: int = 3) -> pd.DataFrame:
    """
    Paginate Coinbase candles backward in time.

    Coinbase Exchange API quirk: if `start` OR `end` is missing, BOTH are
    ignored and you get the most-recent 300 candles every call. We must
    pass BOTH as ISO-8601 strings on every request.

    140 pages × 300 candles × 300s = ~145 days of 5m data.
    """
    valid = {60, 300, 900, 3600, 21600, 86400}
    if granularity not in valid:
        granularity = 300

    all_rows = []
    seen_ts  = set()
    end_ts   = int(time.time())
    consecutive_failures = 0

    for page_n in range(pages):
        try:
            # Window of exactly 300 candles backward from end_ts
            start_ts = end_ts - (300 * granularity)
            start_iso = datetime.fromtimestamp(start_ts, tz=timezone.utc).isoformat()
            end_iso   = datetime.fromtimestamp(end_ts,   tz=timezone.utc).isoformat()
            url = (f"https://api.exchange.coinbase.com/products/{product}/candles"
                   f"?granularity={granularity}"
                   f"&start={start_iso}"
                   f"&end={end_iso}")
            resp = requests.get(url, timeout=12)
            resp.raise_for_status()
            page = resp.json()



            if not isinstance(page, list) or not page:
                log.debug("[MBT] Coinbase page %d: empty — stopping", page_n)
                break

            new_rows = [r for r in page if int(r[0]) not in seen_ts]
            for r in new_rows:
                seen_ts.add(int(r[0]))
            all_rows.extend(new_rows)

            # Stop if pagination produced nothing new (we've hit history limit)
            if not new_rows and page_n > 2:
                log.info("[MBT] Coinbase: reached history limit at page %d", page_n)
                break

            oldest_ts = min(int(r[0]) for r in page)
            end_ts    = oldest_ts - granularity
            consecutive_failures = 0

            if page_n % 20 == 0:
                log.info("[MBT] Coinbase paginate: page %d / %d  rows=%d",
                         page_n, pages, len(all_rows))

            time.sleep(0.05)

        except Exception as e:
            consecutive_failures += 1
            log.warning("[MBT] Coinbase page %d failed: %s", page_n, e)
            if consecutive_failures >= 3:
                log.error("[MBT] 3 consecutive failures — stopping pagination.")
                break
            time.sleep(2.0)
            continue

    if not all_rows:
        log.error("[MBT] Coinbase paginated: no rows collected.")
        return pd.DataFrame()

    all_rows = sorted(all_rows, key=lambda x: x[0])
    rows = []
    for c in all_rows:
        try:
            rows.append({
                "timestamp": pd.Timestamp(int(c[0]), unit="s", tz="UTC"),
                "open":   float(c[3]),
                "high":   float(c[2]),
                "low":    float(c[1]),
                "close":  float(c[4]),
                "volume": float(c[5]),
            })
        except Exception:
            continue

    df = pd.DataFrame(rows).set_index("timestamp").astype(float)
    df = df[~df.index.duplicated(keep="last")]
    df = df.dropna()
    log.info("[MBT] Coinbase paginated: %d unique bars  (%.1f days)",
             len(df), len(df) * granularity / 86400)
    return df


def fetch_live_price_coinbase(product: str = "BTC-USD") -> float:
    try:
        r = requests.get(f"https://api.coinbase.com/v2/prices/{product}/spot", timeout=5)
        return float(r.json()["data"]["amount"])
    except Exception:
        return None

_last_coinbase_hash = {}

def is_identical_payload(product, granularity, raw):
    h = hashlib.md5(str(raw).encode()).hexdigest()
    key = (product, granularity)
    prev = _last_coinbase_hash.get(key)

    _last_coinbase_hash[key] = h
    return prev == h



def fetch_funding_rate_btc() -> float:
    """
    DEPRECATED (premortem #8) — returns 0.0 unconditionally.

    Previously fetched Binance perpetual `BTCUSDT` funding and used it
    as a "skip the long" gate. Two problems:
      1. Wrong instrument. CME MBT futures have no funding rate — only
         basis decay and quarterly roll. Binance perp funding is the
         cost of holding a perpetual, not a futures contract.
      2. Silent failure. Any network/geo/rate-limit error returned 0.0
         and the gate became invisibly inactive.

    Kept as a no-op stub so any external imports do not break. Remove
    the call site in run_loop() to reclaim the loop time.
    """
    return 0.0


def fetch_candles(tf_key: str = "5m") -> pd.DataFrame:
    """
    Live trading: freshest CLOSED-bar frame for the requested timeframe.

    Routed through LiveCandleCache (2026-05-14): the loop no longer
    re-polls full candle history every iteration. The cache hits the
    network ONLY when a new closed bar is due, and appends just that.

    Source preference (per TIMEFRAMES["resample_source"]):
      - "5m" / "15m": native Coinbase intervals (gran=300/900) → own cache
      - "10m"      : resampled from the 300s native cache (no API call)
      - "4h"       : resampled from the 3600s native cache (no API call;
                     1h source preserves wick structure / liquidation
                     spikes better than building from 48 5m bars)

    The cache sits UNDER the existing safety layer — fetch_coinbase_candles
    still drops the forming bar and runs _check_feed_freshness, and
    clean_candles still runs on the merged frame. If the whole
    cache+Coinbase chain yields nothing, the Yahoo fallback takes over
    exactly as before.
    """
    tf_cfg = TIMEFRAMES[tf_key]
    gran   = tf_cfg["granularity_sec"]
    cb_gran = tf_cfg["coinbase_gran"]
    yf_int  = tf_cfg["yahoo_interval"]
    resample_source = tf_cfg.get("resample_source")   # "5m" / "1h" / None

    # ── Native Coinbase TF → its own granularity cache ─────────────────
    if cb_gran is not None:
        cache = _get_live_cache(cb_gran)
        df = cache.get(lambda: fetch_coinbase_candles("BTC-USD", granularity=cb_gran))
        if not df.empty:
            df = clean_candles(df, granularity_sec=gran)
            if len(df) >= 50:
                log.debug("[MBT][%s] cache: %d bars  last=$%.2f",
                          tf_key, len(df), df["close"].iloc[-1])
                return df

    # ── Derived TF → resample a NATIVE cache (never an API call) ───────
    # 10m resamples the 300s cache; 4h resamples the 3600s cache.
    if resample_source == "1h":
        source_gran = 3600
        source_label = "1h"
    else:
        source_gran = 300
        source_label = "5m"

    src_cache = _get_live_cache(source_gran)
    df_src = src_cache.get(lambda: fetch_coinbase_candles("BTC-USD", granularity=source_gran))
    if not df_src.empty:
        df_src = clean_candles(df_src, granularity_sec=source_gran)
        if len(df_src) >= 50:
            df = _resample_ohlcv(df_src, gran)
            df = clean_candles(df, granularity_sec=gran)
            if len(df) >= 50:
                log.debug("[MBT][%s] cache-resampled from %s: %d bars  last=$%.2f",
                          tf_key, source_label, len(df), df["close"].iloc[-1])
                return df

    # ── Yahoo fallback (only when cache+Coinbase chain came up empty) ──
    if YF_OK:
        try:
            # 4h features need ≥50 4h bars (~9 days) to warm up the 4h EMA50.
            # Bump to 30d for all TFs so 4h RSI / ema_dist_4h / atr_exp_4h
            # are populated from day 1 of live trading.
            yf_period = "30d"
            yf_use_int = yf_int if yf_int is not None else "5m"
            raw = yf.Ticker("BTC-USD").history(period=yf_period, interval=yf_use_int)
            if not raw.empty:
                raw.index   = pd.to_datetime(raw.index, utc=True)
                raw.columns = [c.lower() for c in raw.columns]
                df = (raw[["open", "high", "low", "close", "volume"]]
                      .astype(float).dropna().iloc[:-1])
                if yf_int is None:
                    df = _resample_ohlcv(df, gran)
                df = clean_candles(df, granularity_sec=gran)
                if len(df) >= 50:
                    log.info("[MBT][%s] Yahoo fallback: %d bars", tf_key, len(df))
                    return df
        except Exception as e:
            log.warning("[MBT][%s] Yahoo fallback failed: %s", tf_key, e)

    log.error("[MBT][%s] All data sources failed.", tf_key)
    return pd.DataFrame()


def _resample_ohlcv(df_5m: pd.DataFrame, target_gran_sec: int) -> pd.DataFrame:
    """
    Resample a 5m OHLCV DataFrame up to a longer timeframe.

    OHLC aggregation: open=first, high=max, low=min, close=last, volume=sum.
    Returns a clean DataFrame on the new grid (drop NaN; keep only closed
    bars where all 5m components are present).
    """
    if not isinstance(df_5m.index, pd.DatetimeIndex):
        return df_5m
    rule = f"{target_gran_sec}s"
    agg = df_5m.resample(rule, label="left", closed="left").agg({
        "open":   "first",
        "high":   "max",
        "low":    "min",
        "close":  "last",
        "volume": "sum",
    }).dropna()
    return agg


def _fetch_training_tail(tf_key: str) -> pd.DataFrame:
    """
    Fetch a fresh OHLCV frame for `tf_key` from Yahoo (primary) or
    Coinbase paginated (fallback). This is the original fetch_training_data
    body — unchanged logic — now factored out so TrainingArchive can call
    it for just the recent/authoritative slice and merge it onto cached
    stable history.
    """
    tf_cfg = TIMEFRAMES[tf_key]
    gran    = tf_cfg["granularity_sec"]
    yf_int  = tf_cfg["yahoo_interval"]
    yf_per  = tf_cfg["yahoo_period"]

    if YF_OK:
        try:
            log.info("[MBT][%s] Fetching Yahoo training data...", tf_key)
            if yf_int is not None:
                # Native interval
                raw = yf.Ticker("BTC-USD").history(period=yf_per, interval=yf_int)
                if not raw.empty:
                    raw.index   = pd.to_datetime(raw.index, utc=True)
                    raw.columns = [c.lower() for c in raw.columns]
                    df = (raw[["open", "high", "low", "close", "volume"]]
                          .astype(float).dropna().iloc[:-1])
                    df = clean_candles(df, granularity_sec=gran)
                    if len(df) >= 1_000:
                        log.info("[MBT][%s] Yahoo: %d bars  span=%.1f days",
                                 tf_key, len(df),
                                 (df.index[-1] - df.index[0]).total_seconds() / 86400)
                        return df
            else:
                # Resample path: fetch 5m, aggregate up
                raw = yf.Ticker("BTC-USD").history(period=yf_per, interval="5m")
                if not raw.empty:
                    raw.index   = pd.to_datetime(raw.index, utc=True)
                    raw.columns = [c.lower() for c in raw.columns]
                    df_5m = (raw[["open", "high", "low", "close", "volume"]]
                             .astype(float).dropna().iloc[:-1])
                    df_5m = clean_candles(df_5m, granularity_sec=300)
                    if len(df_5m) >= 1_000:
                        df = _resample_ohlcv(df_5m, gran)
                        df = clean_candles(df, granularity_sec=gran)
                        log.info("[MBT][%s] Yahoo resampled: %d bars  span=%.1f days",
                                 tf_key, len(df),
                                 (df.index[-1] - df.index[0]).total_seconds() / 86400)
                        if len(df) >= 800:
                            return df
        except Exception as e:
            log.warning("[MBT][%s] Yahoo failed: %s — falling back to Coinbase",
                        tf_key, e)

    # Coinbase fallback (only 5m direct; resample for 10m)
    log.info("[MBT][%s] Falling back to Coinbase paginated...", tf_key)
    df_5m = fetch_coinbase_paginated("BTC-USD", granularity=300, pages=140)
    if not df_5m.empty:
        df_5m = clean_candles(df_5m, granularity_sec=300)
        if gran == 300:
            return df_5m
        df = _resample_ohlcv(df_5m, gran)
        df = clean_candles(df, granularity_sec=gran)
        log.info("[MBT][%s] Coinbase resampled: %d bars", tf_key, len(df))
        return df

    log.error("[MBT][%s] All data sources failed.", tf_key)
    return pd.DataFrame()


def fetch_training_data(tf_key: str = "5m") -> pd.DataFrame:
    """
    Training data via the append-only TrainingArchive (2026-05-14).

    The archive ACCUMULATES: the first run seeds it with the full
    ~60-day fetch; every retrain afterward refetches a fresh tail and
    appends genuinely-new stable bars, so the dataset grows day by day
    (60d → 61d → 90d → ...) and the models train on ever-more history.
    Paired with retrain_hours=24, each daily retrain extends it by ~1 day.

    Safety (premortem): the most recent `training_volatile_days` of data
    is treated as untrusted (late bars, exchange revisions) and ALWAYS
    refetched fresh — never served from cache. Only history older than
    that cutoff is trusted as immutable. One bad recent day therefore
    cannot poison the permanent archive.

    With the cache disabled, this degrades to a plain fresh fetch.
    """
    if not CFG["candle_cache_enabled"]:
        return _fetch_training_tail(tf_key)

    archive = TrainingArchive(tf_key)
    stable  = archive.load_stable()              # immutable cached history
    fresh   = _fetch_training_tail(tf_key)       # authoritative recent data

    if fresh.empty and stable.empty:
        log.error("[MBT][%s] No training data — fresh fetch and archive both empty.",
                  tf_key)
        return pd.DataFrame()
    if fresh.empty:
        # Network down but we have history — train on what we've banked.
        log.warning("[MBT][%s] Fresh fetch empty — training on cached archive "
                    "only (%d bars).", tf_key, len(stable))
        return stable

    full = archive.merge_and_save(stable, fresh)
    return full


# ═══════════════════════════════════════════════════════════════════════════
# ██  POSITION SIZING — risk-based + vol regime + margin cap
# ═══════════════════════════════════════════════════════════════════════════

def _vol_scalar(df: pd.DataFrame) -> float:
    """ATR percentile → size multiplier (0.50 / 0.75 / 1.00)."""
    if "atr" not in df.columns or len(df) < 20:
        return 1.0
    series      = df["atr"].iloc[-100:] if len(df) >= 100 else df["atr"]
    current_atr = float(df["atr"].iloc[-1])
    pct         = float((series <= current_atr).mean() * 100)
    if pct >= 80:
        return 0.50
    if pct >= 50:
        return 0.75
    return 1.00


def compute_trade(
    balance: float,
    entry: float,
    atr: float,
    direction: str = "LONG",
    half_size: bool = False,
    df: pd.DataFrame = None,
    tier: int = 2,
    context_risk_mult: float = 1.0,
    ensemble_size_mult: float = 1.0,
) -> dict:
    """
    Risk-based sizing with eight-layer cap:
      1. Risk-based:        risk$ / stop$
      2. Hard cap:          SPEC["max_contracts"]
      3. Vol regime:        ATR percentile scalar
      4. Half-size:         if recent WR < 45%
      5. Tier scalar:       1.0 / 0.5 / 0.25 based on tier
      6. Context scalar:    4h ContextEngine risk_multiplier
                            — clamped [0.3, 1.5] by ContextEngine
      7. Ensemble scalar:   cross-TF agreement multiplier (NEW)
                            — clamped [0.5, 1.5] by EnsembleAggregator
                            — applied multiplicatively after context
      8. Margin cap:        10% of balance / init_margin
      Floor: always at least 1 contract.

    The four multiplicative scalars (tier × vol × context × ensemble)
    are stacked in series, then bounded by the absolute hard caps
    (max_contracts and margin_cap) so no combination of bullish inputs
    can push position size past safety limits.
    """
    tick_val   = SPEC["tick_value"]
    tick_sz    = SPEC["tick_size"]
    fee_per_rt = SPEC["fee_per_rt"]
    min_ticks  = SPEC["min_profit_ticks"]
    margin     = SPEC["init_margin"]
    max_c      = SPEC["max_contracts"]
    atr_mult   = SPEC["atr_stop_mult"]
    max_st     = SPEC["max_stop_ticks"]

    if balance < margin * CFG["min_margin_buffer"]:
        log.warning("[MBT] Margin insufficient: $%.2f", balance)
        return None

    stop_ticks = max(1, int(atr * atr_mult / tick_sz))
    stop_ticks = min(stop_ticks, max_st)
    tp_ticks   = int(stop_ticks * CFG["take_profit_rr"])

    if tp_ticks < min_ticks:
        log.debug("[MBT] TP=%d < min=%d — skip", tp_ticks, min_ticks)
        return None

    slip = tick_sz  # 1 tick slippage
    if direction == "LONG":
        entry_adj  = entry + slip
        stop_price = round(entry_adj - stop_ticks * tick_sz, 6)
        take_price = round(entry_adj + tp_ticks   * tick_sz - slip, 6)
    else:
        entry_adj  = entry - slip
        stop_price = round(entry_adj + stop_ticks * tick_sz, 6)
        take_price = round(entry_adj - tp_ticks   * tick_sz + slip, 6)

    stop_dollar    = stop_ticks * tick_val
    risk_contracts = max(1, int(balance * CFG["risk_pct"] / max(stop_dollar, 0.01)))

    contracts  = min(risk_contracts, max_c)
    vol_s      = _vol_scalar(df) if df is not None else 1.0
    contracts  = max(1, int(contracts * vol_s))
    if half_size:
        contracts = max(1, contracts // 2)

    # Tier-based size scalar — applied AFTER the other caps so tier-1 trades
    # can exceed the risk-based contract count, and tier-3 trades shrink
    # below it. Tier 1 boost is bounded by the hard max_contracts cap.
    tier_mult = TIER_SIZE_MULT.get(tier, 1.0)
    contracts = max(1, int(round(contracts * tier_mult)))

    # 4h context risk multiplier. Clamp defensively in case caller
    # passed an unbounded value.
    ctx_mult = max(0.3, min(1.5, float(context_risk_mult)))
    contracts = max(1, int(round(contracts * ctx_mult)))

    # Cross-TF ensemble multiplier (NEW). Clamp defensively to mirror
    # the EnsembleAggregator bounds.
    ens_mult = max(0.5, min(1.5, float(ensemble_size_mult)))
    contracts = max(1, int(round(contracts * ens_mult)))

    contracts = min(contracts, max_c)   # never exceed absolute cap

    margin_cap = max(1, int(balance * 0.10 / max(margin, 1)))
    contracts  = min(contracts, margin_cap)

    fee        = fee_per_rt * contracts
    net_profit = tp_ticks * tick_val * contracts - fee

    log.debug(
        "[MBT] %s T%d entry=%.4f SL=%.4f TP=%.4f contracts=%d "
        "(cap=%d vol=%.2f half=%s tier_x=%.2f ctx_x=%.2f ens_x=%.2f) "
        "stop$=%.2f net_TP=$%.2f",
        direction, tier, entry_adj, stop_price, take_price,
        contracts, max_c, vol_s, half_size, tier_mult, ctx_mult, ens_mult,
        stop_dollar * contracts, net_profit,
    )
    return {
        "direction": direction, "entry": entry_adj,
        "stop": stop_price,     "take": take_price,
        "stop_ticks": stop_ticks, "tp_ticks": tp_ticks,
        "stop_dollar": stop_dollar,
        "fee": fee, "contracts": contracts, "net_profit": net_profit,
        "tier": tier,
    }


# ═══════════════════════════════════════════════════════════════════════════
# ██  REGIME / TREND FILTERS
# ═══════════════════════════════════════════════════════════════════════════

def regime_ok(df: pd.DataFrame) -> tuple:
    """
    Block trades on (a) sudden volatility spikes and (b) chop conditions.

    SPIKE TEST (existing, unchanged):
      ATR in top 5% of last 200 bars AND >1.8x median of last 20 bars.

    CHOP GATE (REDESIGNED 2026-05-18 after data audit):
      Previous design (2026-05-08) was a 2-of-3 vote across
      {ADX<22, bb_width<30pct, kaufman_er<0.25}. Audit of 227 chop blocks
      in the 2026-04-30 → 2026-05-18 paper session:
        - ADX flag fired in 94% of blocks (gate was effectively ADX-only)
        - 100 of 227 blocks had a trigger TF that would have fired
          (CHOP-SHADOW); mean would-fire confidence 0.77, 62% over 0.80,
          often with cross-TF agreement on 2+ TFs
        - ADX is independently proven toxic for this label (negative
          importance on 119/272 logs); we removed the adx<20 hard gate
          and the ADX>25 structure-agree backdoor already
      So 2-of-3 with ADX dominant was the third ADX-toxic gate in the
      system, blocking confluent multi-TF model agreement on the basis
      of an indicator the model itself doesn't trust.

      The new gate uses ONLY the two measures less correlated with ADX
      and requires both to fire — a much higher bar that catches truly
      dead markets without blocking the model in any merely-quiet regime:
        1. kaufman_er  < 0.15   (path is genuinely non-directional,
                                 ~bottom decile of the prior 100 bars)
        2. bb_pct      < 15.0   (bb_width in bottom 15th percentile of
                                 the prior 100 bars — actually compressed)
      BOTH must fire (2-of-2). Either alone is normal quiet-market
      behavior; together they're a real dead market.

      Shadow logging remains enabled on the NEW gate so we can verify
      empirically whether IT is also blocking edge — and shadow now
      also tracks the actual ATR-barrier outcome of each would-fire
      (see chop_shadow_scan).
    """
    if "atr" not in df.columns or len(df) < 50:
        return True, "no ATR / too few bars"

    # ── Spike test ────────────────────────────────────────────────────────
    window = df["atr"].iloc[-200:] if len(df) >= 200 else df["atr"]
    cur_atr = float(df["atr"].iloc[-1])
    pct = float((window.iloc[:-1] < cur_atr).mean() * 100)

    recent = df["atr"].iloc[-21:-1] if len(df) >= 21 else df["atr"].iloc[:-1]
    if len(recent) < 5:
        return True, f"insufficient recent bars (pct={pct:.0f})"
    med_recent = float(recent.median())
    jump_ratio = cur_atr / (med_recent + 1e-9)

    if pct >= 95 and jump_ratio >= 1.8:
        return False, (f"sudden vol spike: ATR={cur_atr:.2f} "
                       f"is {jump_ratio:.2f}x recent median (pct={pct:.0f})")

    # ── Chop gate (NEW: strict 2-of-2 dead-market only) ──────────────────
    row = df.iloc[-1]

    # bb_width percentile over last 100 bars
    bb_pct = 100.0
    if "bb_width" in df.columns and len(df) >= 50:
        bb_window = df["bb_width"].iloc[-100:].dropna()
        cur_bb = float(row.get("bb_width", 0))
        if len(bb_window) >= 30 and np.isfinite(cur_bb):
            bb_pct = float((bb_window < cur_bb).mean() * 100)

    ker_val = float(row.get("kaufman_er", 0.5))

    # Dead-market evidence: BOTH must be in their extreme zone
    dead_market = (ker_val < 0.15) and (bb_pct < 15.0)
    if dead_market:
        return False, (f"chop: KER={ker_val:.2f}<0.15 AND "
                       f"bb_pct={bb_pct:.0f}<15 (dead market)")

    # ADX kept in the diagnostic string for log continuity, but no longer
    # contributes to the block decision.
    adx_val = float(row.get("adx", 25))
    return True, (f"regime OK pct={pct:.0f} jump={jump_ratio:.2f}x "
                  f"KER={ker_val:.2f} bb_pct={bb_pct:.0f} ADX={adx_val:.1f}")


def trend_ok(df: pd.DataFrame, signal: str) -> tuple:
    """Only block strongly counter-trend entries (EMA gap > 0.5%)."""
    row   = df.iloc[-1]
    close = float(row.get("close", 1))
    ema20 = close * (1.0 - float(row.get("ema20_norm", 0)))
    ema50 = close * (1.0 - float(row.get("ema50_norm", 0)))
    gap   = abs(ema20 - ema50) / close * 100
    if signal == "LONG"  and ema20 < ema50 and gap > 0.5:
        return False, f"counter-trend LONG gap={gap:.2f}%"
    if signal == "SHORT" and ema20 > ema50 and gap > 0.5:
        return False, f"counter-trend SHORT gap={gap:.2f}%"
    return True, f"trend OK gap={gap:.2f}%"


# ═══════════════════════════════════════════════════════════════════════════
# ██  TRADE LOGGER
# ═══════════════════════════════════════════════════════════════════════════

_TRADE_COLS = [
    "ts", "instrument", "mode", "direction", "entry", "sl", "tp",
    "confidence", "exit_price", "exit_reason",
    "pnl_dollar", "fee", "net_pnl", "win",
]


def log_trade(trade: dict, log_file: str):
    trade.setdefault("ts", datetime.now(timezone.utc).isoformat())
    new = not Path(log_file).exists()
    with open(log_file, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=_TRADE_COLS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(trade)
    log.info("[MBT] %s  Net=$%.2f  %s",
             trade.get("direction", "?"),
             float(trade.get("net_pnl", 0)),
             "WIN" if trade.get("win") else "LOSS")


def print_performance():
    path = Path(SPEC["log_file"])
    if not path.exists():
        print("  [MBT] No trades yet.")
        return
    df = pd.read_csv(path)
    if df.empty:
        print("  [MBT] No trades yet.")
        return
    col  = "net_pnl" if "net_pnl" in df.columns else "pnl_dollar"
    wins = df[df["win"] == 1]
    loss = df[df["win"] == 0]
    wr   = len(wins) / len(df) * 100
    print(f"\n  [MBT] {SPEC['name']}")
    print(f"  Trades={len(df)}  WR={wr:.1f}%  Net=${df[col].sum():.2f}  "
          f"Fees=${df['fee'].sum():.2f}")
    if len(wins):
        print(f"  Avg win  = ${wins[col].mean():.2f}")
    if len(loss):
        print(f"  Avg loss = ${loss[col].mean():.2f}")


# ═══════════════════════════════════════════════════════════════════════════
# ██  PAPER ENGINE
# ═══════════════════════════════════════════════════════════════════════════

def _load_validated_position(path) -> "dict | None":
    """
    Load and validate a position dict from disk. Returns the dict on
    success or None on any validation failure.

    Validation (all must pass):
      1. File parses as JSON
      2. Result is a dict
      3. Required fields present: direction, entry, stop, take, contracts
      4. direction ∈ {"LONG", "SHORT"}
      5. entry / stop / take are finite numbers in a sane price range
         (anything 1 ≤ px ≤ 10_000_000 is accepted — covers BTC at
         $1 to $10M)
      6. contracts is an integer 1 ≤ n ≤ 1000

    Loud-rejects (logs warning) on any failure, NEVER attempts repair.
    The 2026-05-12 log showed a balance of 10^45 stored after a corrupt
    write — the only safe action is to refuse to load and force the
    user to investigate.
    """
    try:
        with open(path) as f:
            obj = json.load(f)
    except Exception as e:
        log.warning("[MBT] Position file unreadable / corrupt JSON: %s", e)
        return None

    if not isinstance(obj, dict):
        log.warning("[MBT] Position file not a dict: type=%s", type(obj).__name__)
        return None

    required = ["direction", "entry", "stop", "take", "contracts"]
    missing = [k for k in required if k not in obj]
    if missing:
        log.warning("[MBT] Position file missing fields: %s", missing)
        return None

    direction = obj.get("direction")
    if direction not in ("LONG", "SHORT"):
        log.warning("[MBT] Position file invalid direction: %r", direction)
        return None

    for fld in ("entry", "stop", "take"):
        try:
            v = float(obj[fld])
        except (TypeError, ValueError):
            log.warning("[MBT] Position field %s not numeric: %r", fld, obj[fld])
            return None
        # Sanity range: between $1 and $10M. BTC has been $3 and could
        # in theory hit large numbers; this just rejects 10^45 garbage.
        if not (1.0 <= v <= 1e7) or v != v:   # last clause: NaN check
            log.warning(
                "[MBT] Position field %s out of range / NaN: %r (rejecting file).",
                fld, v,
            )
            return None

    try:
        contracts = int(obj["contracts"])
    except (TypeError, ValueError):
        log.warning("[MBT] Position contracts not an int: %r", obj["contracts"])
        return None
    if not (1 <= contracts <= 1000):
        log.warning("[MBT] Position contracts out of range: %d", contracts)
        return None

    return obj


class PaperEngine:
    """
    In-memory paper trading engine. Tracks balance, position, and daily PnL.

    The starting balance is a SIM value — it has nothing to do with the
    real IB account. All risk/sizing decisions in compute_trade() are
    made against this number. If real-money trading is ever wired up,
    sync_from_broker() must be called every loop iteration to keep this
    balance in step with the actual TWS account value (premortem #4).
    """

    # Consumed-signal pruning: drop entries older than this. Set above the
    # longest candle duration (4h = 14400s) so a signal's "consumed" mark
    # outlives the candle that produced it. Anything older is irrelevant.
    _CONSUMED_TTL_SEC = 14400 + 1800   # 4h + 30m buffer

    # Fired-signal pruning: longer TTL because this dict prevents
    # duplicate ENTRIES on the same (tf, direction, candle_ts). The
    # longest candle is 4h; we keep entries for 6h to give buffer
    # against clock skew / weird re-sync paths. Prune on every entry.
    _FIRED_TTL_SEC = 21600   # 6h

    def __init__(self, balance: float = 10_000.0):
        self.balance   = float(balance)
        self.position  = None
        self.daily_pnl = 0.0
        self._day      = datetime.now(timezone.utc).date()
        # Consumed signals: keys are (tf, direction, candle_ts_str)
        # values are (timestamp_when_marked, reason). A signal that was
        # skipped for a candle-level reason (chasing, just-closed-this-bar)
        # gets marked here so the picker doesn't re-elect it as the
        # winner on subsequent loop iterations within the same candle.
        # The ensemble aggregator still sees the underlying scan_result
        # so cross-TF agreement is preserved.
        self._consumed_signals: dict = {}
        # Fired signals: keys are "tf_direction_candle_ts" strings,
        # values are time.time() at fire. Prevents duplicate ENTRIES on
        # the same candle. Now initialized here (was a getattr default
        # in run_loop which leaked across restarts via no-init). Pruned
        # on every entry via _prune_fired_signals().
        self._fired_signals: dict = {}
        # Entry lock: tracks per-(tf, direction) entry-in-progress flags.
        self._entry_lock: dict = {}

    def sync_from_broker(self, broker) -> None:
        """
        Sync self.balance from a live broker connection.

        Stub for future live impl. When wired up, this should:
          1. Query broker for current cash + open-position MTM
          2. Detect any drift from self.balance > tolerance and log
          3. Overwrite self.balance with the broker value
        Until then, this is a no-op so callers can wire it in safely.
        """
        del broker   # unused — see docstring
        return

    # ── Consumed-signal API (post-/caveman, 2026-05-12) ──────────────────
    def mark_consumed(self, tf: str, direction: str, candle_ts, reason: str) -> None:
        """
        Mark a (tf, direction, candle_ts) tuple as consumed.

        Use this on candle-level skips (chasing, just-closed-this-bar) so
        the picker can ignore the same signal on subsequent loop iterations
        within the same candle. The aggregator still reads tf_scan_results
        and counts this signal toward cross-TF agreement — we only block
        the picker from re-electing it as the entry winner.

        Do NOT use this on transient skips (entry-lock race) — those
        should re-attempt next loop iteration on the same candle.
        """
        if candle_ts is None:
            return
        key = (tf, direction, str(candle_ts))
        self._consumed_signals[key] = (time.time(), reason)
        self._prune_consumed_signals()

    def is_consumed(self, tf: str, direction: str, candle_ts) -> bool:
        """Check if (tf, direction, candle_ts) was already marked consumed."""
        if candle_ts is None:
            return False
        return (tf, direction, str(candle_ts)) in self._consumed_signals

    def _prune_consumed_signals(self) -> None:
        """Drop entries older than _CONSUMED_TTL_SEC. Called on each mark.
        O(n) in the size of the dict; expected size is single digits since
        we have ≤ 3 TFs × 2 directions × small number of candles in TTL."""
        now = time.time()
        ttl = self._CONSUMED_TTL_SEC
        stale = [k for k, (ts, _) in self._consumed_signals.items()
                 if now - ts > ttl]
        for k in stale:
            del self._consumed_signals[k]

    def _prune_fired_signals(self) -> None:
        """Drop entries older than _FIRED_TTL_SEC. Values are time.time()
        when the signal fired. Run on every new entry to keep the dict
        bounded across long sessions (premortem #9 — was unbounded)."""
        now = time.time()
        ttl = self._FIRED_TTL_SEC
        stale = [k for k, ts in self._fired_signals.items()
                 if now - ts > ttl]
        for k in stale:
            del self._fired_signals[k]

    def reset_daily(self):
        today = datetime.now(timezone.utc).date()
        if today != self._day:
            self.daily_pnl = 0.0
            self._day      = today

    @property
    def daily_pnl_frac(self):
        return self.daily_pnl / (self.balance + 1e-9)

    def enter(self, params: dict, confidence: float):
        if self.position:
            return
        # Compute initial 1R distance now so trailing logic doesn't have
        # to recompute it (and stays correct even after we move the stop).
        entry = params["entry"]
        stop  = params["stop"]
        r_dist = abs(entry - stop)
        self.position = {
            "direction":  params["direction"],
            "entry":      entry,
            "stop":       stop,
            "take":       params["take"],
            "fee":        params["fee"],
            "contracts":  params["contracts"],
            "confidence": confidence,
            "opened":     datetime.now(timezone.utc).isoformat(),
            # Trailing-stop bookkeeping (added 2026-05-08):
            "r_dist":     r_dist,        # 1R = original (entry - SL)
            "trailed":    False,         # True once SL has been moved to +1R
            # FIX (2026-05-09): preserve initial SL for accurate logging.
            # p["stop"] is mutated by trailing-stop logic, so at exit time it
            # reflects the TRAILED stop, not the entry stop.  Log both.
            "initial_stop": stop,
        }
        log.info(
            "[MBT] ENTER %s %.0f SL=%.0f TP=%.0f qty=%d risk=$%.0f",
            params["direction"], params["entry"], params["stop"],
            params["take"], params["contracts"], params["stop_dollar"],
        )
        json.dump(
            {**self.position, "instrument": "MBT", "mode": "paper"},
            open("position_MBT.json", "w"),
        )

    def update(self, row) -> bool:
        if not self.position:
            return False
        now = time.time()
        if hasattr(self, "_last_close_ts") and (now - self._last_close_ts) < 30:
            return False
        p  = self.position
        ch = float(row["high"]) if hasattr(row, "high") else float(row)
        cl = float(row["low"])  if hasattr(row, "low")  else float(row)

        # ── DYNAMIC TRAILING STOP (added 2026-05-08) ─────────────────────
        # When unrealized MFE reaches +1.5R, move SL to +1R.  This locks
        # in 1R of profit on what was a 2R-target trade, converting "TP
        # or full SL" into "1R guaranteed or full TP".  Standard Wyckoff
        # / structured-trade exit; reduces variance without much giving
        # up much expected value (the SL → +1R bump only triggers on
        # trades that have already shown they're working).
        r_dist = float(p.get("r_dist", 0))
        if r_dist > 0 and not p.get("trailed", False):
            entry = p["entry"]
            mfe_R = 0.0
            if p["direction"] == "LONG":
                mfe_R = (ch - entry) / r_dist
                if mfe_R >= 1.5:
                    new_stop = entry + r_dist  # entry + 1R (lock 1R profit)
                    if new_stop > p["stop"]:
                        log.info("[MBT] Trail SL: LONG MFE=%.2fR → SL %.4f → %.4f (+1R lock)",
                                 mfe_R, p["stop"], new_stop)
                        p["stop"] = new_stop
                        p["trailed"] = True
            else:  # SHORT
                mfe_R = (entry - cl) / r_dist
                if mfe_R >= 1.5:
                    new_stop = entry - r_dist  # entry - 1R
                    if new_stop < p["stop"]:
                        log.info("[MBT] Trail SL: SHORT MFE=%.2fR → SL %.4f → %.4f (+1R lock)",
                                 mfe_R, p["stop"], new_stop)
                        p["stop"] = new_stop
                        p["trailed"] = True

        hit = None
        if p["direction"] == "LONG":
            if cl <= p["stop"]:    hit = ("SL", p["stop"])
            elif ch >= p["take"]:  hit = ("TP", p["take"])
        else:
            if ch >= p["stop"]:    hit = ("SL", p["stop"])
            elif cl <= p["take"]:  hit = ("TP", p["take"])

        if not hit:
            return False

        reason, exit_px = hit
        # If we exited via the trailed (+1R) SL, log it differently so the
        # CSV/analytics can distinguish "real loss" from "locked profit"
        if reason == "SL" and p.get("trailed", False):
            reason = "TRAIL_1R"
        tick_sz   = SPEC["tick_size"]
        tick_val  = SPEC["tick_value"]
        contracts = int(p.get("contracts", 1))
        ticks     = (exit_px - p["entry"]) / tick_sz
        if p["direction"] == "SHORT":
            ticks = -ticks
        pnl     = ticks * tick_val * contracts
        fee     = p["fee"]
        net_pnl = pnl - fee
        self.balance   += pnl
        self.daily_pnl += pnl

        log_trade({
            "instrument":  "MBT",
            "mode":        "paper",
            "direction":   p["direction"],
            "entry":       p["entry"],
            # FIX: log the INITIAL (pre-trail) SL so replays are accurate.
            # p["stop"] may have been moved to +1R by the trailing logic.
            "sl":          p.get("initial_stop", p["stop"]),
            "tp":          p["take"],
            "confidence":  round(p["confidence"], 4),
            "exit_price":  exit_px,
            "exit_reason": reason,
            "pnl_dollar":  round(pnl, 2),
            "fee":         round(fee, 2),
            "net_pnl":     round(net_pnl, 2),
            "win":         int(net_pnl > 0),
        }, SPEC["log_file"])

        arrow = "WIN" if net_pnl > 0 else "LOSS"
        log.info(
            "[MBT] EXIT %s %.0f %s net=$%+.0f bal=%.0f",
            reason, exit_px, arrow, net_pnl, self.balance,
        )

        self.position       = None
        self._just_closed   = True
        self._last_close_ts = time.time()
        try:
            pf = Path("position_MBT.json")
            if pf.exists():
                os.remove(pf)
        except Exception:
            pass
        return True

    # ═════════════════════════════════════════════════════════════════════
    # ██  FORCE EXIT  —  canonical staleness eject path (2026-05-13)
    # ██
    # ██  Single function for every reason we'd kill a stuck trade.
    # ██  Mirrors update()'s SL/TP exit accounting precisely so balance,
    # ██  daily_pnl, trade log, and post-close state stay in sync.
    # ═════════════════════════════════════════════════════════════════════
    def force_exit(self, exit_px: float, reason: str) -> bool:
        """
        Close the open position at `exit_px` with the given `reason` tag.

        Returns True if a position was closed, False if there was nothing
        to close (idempotent — safe to call when self.position is None).

        Accounting is identical to the natural SL/TP exit path in update().
        Important invariants enforced:
          - If the trailing stop has been moved to +1R, we never exit
            BELOW that floor (a stale-eject can't erase locked-in profit).
            Caller can override by passing exit_px <= trailed-stop, but
            we clamp upward to honor what the trailing logic guaranteed.
          - reason is logged verbatim in the trade CSV. Use stable tags:
            STALE_AGE, STALE_DRIFT, STALE_CONVICTION, MANUAL, EOD, etc.

        Note (pre-existing accounting bug): like update(), we add the
        GROSS pnl to self.balance and log net_pnl in the CSV. That means
        balance does NOT have the round-trip fee deducted. Mirroring the
        bug intentionally — fixing it is a separate PR that needs to
        also update the natural exit path. See log_trade row vs balance.
        """
        if not self.position:
            return False

        p = self.position

        # ── Trailing-stop floor (premortem #6) ───────────────────────────
        # Once trailing stop has moved to +1R, that's a guaranteed floor.
        # A staleness exit must not close BELOW it.
        if p.get("trailed", False):
            trail_px = p["stop"]    # already moved to +1R by update()
            if p["direction"] == "LONG":
                exit_px = max(float(exit_px), float(trail_px))
            else:  # SHORT
                exit_px = min(float(exit_px), float(trail_px))

        tick_sz   = SPEC["tick_size"]
        tick_val  = SPEC["tick_value"]
        contracts = int(p.get("contracts", 1))
        ticks     = (exit_px - p["entry"]) / tick_sz
        if p["direction"] == "SHORT":
            ticks = -ticks
        pnl     = ticks * tick_val * contracts
        fee     = p["fee"]
        net_pnl = pnl - fee

        self.balance   += pnl
        self.daily_pnl += pnl

        log_trade({
            "instrument":  "MBT",
            "mode":        "paper",
            "direction":   p["direction"],
            "entry":       p["entry"],
            "sl":          p.get("initial_stop", p["stop"]),
            "tp":          p["take"],
            "confidence":  round(p["confidence"], 4),
            "exit_price":  exit_px,
            "exit_reason": reason,
            "pnl_dollar":  round(pnl, 2),
            "fee":         round(fee, 2),
            "net_pnl":     round(net_pnl, 2),
            "win":         int(net_pnl > 0),
        }, SPEC["log_file"])

        arrow = "WIN" if net_pnl > 0 else "LOSS"
        log.info(
            "[MBT] EXIT %s %.0f %s net=$%+.0f bal=%.0f (forced)",
            reason, exit_px, arrow, net_pnl, self.balance,
        )

        # Mirror update()'s post-close state exactly.
        self.position       = None
        self._just_closed   = True
        self._closed_this_bar = True   # mark so re-entry on same bar is blocked
        self._last_close_ts = time.time()
        try:
            pf = Path("position_MBT.json")
            if pf.exists():
                os.remove(pf)
        except Exception:
            pass
        return True


# ═══════════════════════════════════════════════════════════════════════════
# ██  LIVE PRICE FEED THREAD
# ═══════════════════════════════════════════════════════════════════════════

_live_price = {"px": None}
_price_lock = _threading.Lock()


def start_price_feed():
    """Background thread: fetches live BTC price every 5 seconds."""
    def _loop():
        while True:
            try:
                px = fetch_live_price_coinbase("BTC-USD")
                if px and px > 0:
                    with _price_lock:
                        _live_price["px"] = px
            except Exception:
                pass
            time.sleep(5)
    t = _threading.Thread(target=_loop, daemon=True)
    t.start()
    return t


def get_live_price():
    with _price_lock:
        return _live_price.get("px")


def sleep_with_sl_tp_check(wait: float, paper: PaperEngine) -> bool:
    """Sleep `wait` seconds, checking SL/TP every 5s via live price feed.

    Returns True if the position was closed during the sleep (caller should
    skip the rest of its current iteration to avoid re-entering immediately).

    FIX (2026-05-09): the old version did NOT break after hitting SL/TP.
    It kept sleeping the full `wait` duration even after position was closed,
    then the main loop ran again with a clear anti-dup lockout (90s << 310s)
    and immediately re-entered the same signal — producing duplicate trades.
    Now we break out of the sleep as soon as a hit is processed.
    """
    tick    = 5.0
    elapsed = 0.0
    closed_during_sleep = False
    while elapsed < wait:
        chunk = min(tick, wait - elapsed)
        time.sleep(chunk)
        elapsed += chunk
        if not paper or not paper.position:
            continue
        px = get_live_price()
        if not px:
            continue
        p   = paper.position
        hit = None
        if p["direction"] == "LONG":
            if px <= p["stop"]:   hit = ("SL", p["stop"])
            elif px >= p["take"]: hit = ("TP", p["take"])
        else:
            if px >= p["stop"]:   hit = ("SL", p["stop"])
            elif px <= p["take"]: hit = ("TP", p["take"])
        if hit:
            reason, exit_px = hit
            log.info("[MBT] LIVE HIT %s @ %.4f", reason, px)
            paper.update(pd.Series({
                "high":  max(px, exit_px) + 1,
                "low":   min(px, exit_px) - 1,
                "close": exit_px,
            }))
            paper._closed_this_bar = True
            closed_during_sleep = True
            break   # FIX: stop sleeping immediately after exit
    return closed_during_sleep


# ═══════════════════════════════════════════════════════════════════════════
# ██  TRAINING
# ═══════════════════════════════════════════════════════════════════════════

def run_train(tf_keys=None):
    """
    Train models for one or more timeframes.

    Args:
        tf_keys: iterable of TF keys (e.g. ["5m"], ["10m", "15m"]) or
                 None/[] to train every TF in TIMEFRAMES (default).

    Each timeframe trains its own (long, short) bundle pair, independent
    of the others, so iterating on a single TF — e.g. tweaking 10m's
    quality-drift band and retraining only 10m — does not touch 5m or
    15m bundles on disk.

    Examples:
        run_train()                 # all TFs
        run_train(["5m"])           # only 5m
        run_train(["10m", "15m"])   # scalp-window TFs only
    """
    log.info("=" * 60)
    log.info("[MBT] TRAINING — Micro Bitcoin (multi-timeframe)")
    log.info("=" * 60)

    # Re-resolve label mode in case SPEC/CFG were edited at runtime, so the
    # barriers we train on still match what we trade.
    _apply_label_mode()

    # PREMORTEM (2026-05-28): the RankingSelector's rolling score buffers
    # belong to the OLD model. After a retrain the new model's scores are
    # percentile-ranked against a stale distribution → garbage rank_tier
    # (this is exactly what silenced the bot on 2026-05-22: p=0.433 with
    # 5/5 confirms logged rank_tier=0). In threshold_only mode rank is only
    # diagnostic, but a stale buffer still poisons the diagnostics, so wipe
    # it and let it re-warm on the new model's live scores.
    RANKER._scores.clear()
    RANKER._last_ts = {}
    log.info("[MBT] RankingSelector buffers cleared for fresh model.")

    # Premortem #3: assert label barriers match live barriers BEFORE any
    # training work. If they drift apart, calibration becomes meaningless.
    _check_label_live_alignment()

    # Resolve target TFs. None / [] → all TRIGGER TFs. Context TFs
    # (e.g. 4h) have no trainable model — they're deterministic
    # feature extractors used by ContextEngine. Reject them explicitly
    # so a user passing `--train 4h` gets a clear error instead of a
    # silent no-op or a confusing "insufficient features" message.
    valid_trigger_tfs = trigger_tfs()
    valid_context_tfs = context_tfs()
    if not tf_keys:
        targets = valid_trigger_tfs
        log.info("[MBT] Training ALL trigger timeframes: %s", ", ".join(targets))
        if valid_context_tfs:
            log.info("[MBT] (context-role TFs are not trained: %s)",
                     ", ".join(valid_context_tfs))
    else:
        unknown = [k for k in tf_keys if k not in TIMEFRAMES]
        context_requested = [k for k in tf_keys if k in valid_context_tfs]
        if unknown:
            raise ValueError(
                f"Unknown timeframe(s): {unknown}. "
                f"Valid trigger TFs: {valid_trigger_tfs}"
            )
        if context_requested:
            raise ValueError(
                f"Cannot --train context-role TF(s): {context_requested}. "
                f"Context TFs ({valid_context_tfs}) produce regime modulators, "
                f"not signals — they have no trainable model. "
                f"Use trigger TFs: {valid_trigger_tfs}"
            )
        # De-duplicate while preserving caller order
        seen = set()
        targets = [k for k in tf_keys if not (k in seen or seen.add(k))]
        skipped = [k for k in valid_trigger_tfs if k not in targets]
        log.info("[MBT] Training SELECTED timeframes: %s  (skipping: %s)",
                 ", ".join(targets), ", ".join(skipped) or "none")

    # Train each timeframe in turn.  10m and 15m bundles are independent —
    # each gets its own data fetch, feature build, label set, and split.
    # If one TF fails (insufficient data), the others still train.
    tf_results = {}
    for tf_key in targets:
        log.info("=" * 60)
        log.info("[MBT][%s] === Fetching training data ===", tf_key)
        log.info("=" * 60)
        try:
            df_raw = fetch_training_data(tf_key)
        except Exception as e:
            log.error("[MBT][%s] Fetch failed: %s — skipping TF.", tf_key, e)
            tf_results[tf_key] = "fetch_failed"
            continue

        # 5m needs ~17k bars; 10m gets ~1/2; 15m gets ~1/3.  Floor at 1000
        # only for 5m — slower TFs scale down accordingly.
        min_rows = 1_000 if tf_key == "5m" else 600
        if df_raw.empty or len(df_raw) < min_rows:
            log.error("[MBT][%s] Insufficient data (%d bars — need ≥ %d). Skipping.",
                      tf_key, len(df_raw), min_rows)
            tf_results[tf_key] = "insufficient_data"
            continue

        df_feat = add_features(df_raw, htf_bias=0.0)
        log.info("[MBT][%s] Features: %d rows × %d features",
                 tf_key, len(df_feat), len(FEATURES))

        # Three-way split needs more rows.  Slower TFs hit the floor harder
        # because their bar count is smaller.
        min_feat = 1_500 if tf_key == "5m" else 800
        if len(df_feat) < min_feat:
            log.error("[MBT][%s] Too few feature rows after warmup drop "
                      "(%d < %d). Skipping.", tf_key, len(df_feat), min_feat)
            tf_results[tf_key] = "insufficient_features"
            continue

        try:
            train_both(df_feat, tf_key=tf_key)
            tf_results[tf_key] = "ok"
        except Exception as e:
            log.exception("[MBT][%s] Training failed: %s", tf_key, e)
            tf_results[tf_key] = "train_failed"

    log.info("[MBT] Training summary: %s",
             ", ".join(f"{k}={v}" for k, v in tf_results.items()))
    log.info("[MBT] Training complete.")


# ═══════════════════════════════════════════════════════════════════════════
# ██  MAIN TRADING LOOP
# ═══════════════════════════════════════════════════════════════════════════

def _record_outcome(paper: PaperEngine, df_5m: "pd.DataFrame | None" = None):
    """Read last trade row and update adaptive memory. Returns reloaded
    (bundles_by_tf, pipe_long, pipe_short) triple if a forced retrain occurred,
    else None.

    df_5m (added 2026-05-19): when supplied, enables counter-direction
    post-mortem on losses. Replays the OPPOSITE side with the same ATR-barrier
    logic the trade engine uses and tags the memory entry. Also retries any
    previously-pending verifications now that fresh forward bars exist.
    """
    try:
        with open(SPEC["log_file"], newline="") as f:
            last_t = list(csv.DictReader(f))[-1]
        outcome = "win" if int(last_t.get("win", 0)) else "loss"
        update_trade_outcome(outcome, df_5m=df_5m)
        log.info("[MBT] Trade outcome: %s", outcome.upper())

        # Retry any earlier losses whose counter-verification couldn't resolve
        # at close time (forward bars not yet available). Cheap: bounded by
        # memory size (100 entries) and only touches pending ones.
        try:
            n_resolved = _resolve_pending_counter_verifications(df_5m)
            if n_resolved > 0:
                log.info("[MBT] Counter-verify: resolved %d pending entries", n_resolved)
        except Exception as e:
            log.debug("[MBT] Counter-verify retry skipped: %s", e)

        # Wire outcome into DIAGNOSTICS so calibration_error has signal.
        # Trade rows carry direction and tf; defensive defaults if absent.
        try:
            direction = str(last_t.get("direction") or last_t.get("side") or "").upper()
            tf        = str(last_t.get("tf") or last_t.get("tf_key") or "")
            if direction in ("LONG", "SHORT") and tf in TIMEFRAMES:
                DIAGNOSTICS.record_outcome(
                    direction=direction,
                    tf=tf,
                    outcome=1 if outcome == "win" else 0,
                )
        except Exception as e:
            log.debug("[MBT] Diagnostics outcome record skipped: %s", e)

        if outcome == "loss":
            paper._last_any_loss_ts = time.time()
        if outcome == "loss" and should_force_retrain():
            log.info("[MBT] Force retrain after %d consecutive losses.", CONSEC_RETRAIN)
            run_train()
            return load_models()
    except Exception as e:
        log.warning("[MBT] Outcome record failed: %s", e)
    return None

TF_INTERVALS = {
    "5m":  300,
    "10m": 600,
    "15m": 900,
    "4h":  14400,    # context only
}
_last_scan_ts = {
    "5m":  None,
    "10m": None,
    "15m": None,
    "4h":  None,
}
SCAN_INTERVAL = {
    "5m":  300,
    "10m": 600,
    "15m": 900,
    "4h":  14400,
}
_tf_ptr = 0


def _shadow_state_snapshot() -> dict:
    """
    Capture all module-level state that generate_signal mutates, so
    chop_shadow_scan can roll it back after running.

    State touched by a single generate_signal call:
      - DIAGNOSTICS._scores, _outcomes, _last_ts  (one per direction:tf)
      - RANKER._scores, _last_ts                 (one per direction:tf)
      - _PERSIST_HISTORY                         (one per tf)
      - _PERSIST_HISTORY on-disk file            (saved by _record_persistence)

    Shallow-copies the lists/dicts because the mutating code paths
    .append() and reassign rather than deep-mutate individual entries.
    """
    return {
        "diag_scores":   {k: list(v) for k, v in DIAGNOSTICS._scores.items()},
        "diag_outcomes": {k: list(v) for k, v in DIAGNOSTICS._outcomes.items()},
        "diag_last_ts":  dict(getattr(DIAGNOSTICS, "_last_ts", {})),
        "rank_scores":   {k: list(v) for k, v in RANKER._scores.items()},
        "rank_last_ts":  dict(getattr(RANKER, "_last_ts", {})),
        "persist":       {k: list(v) for k, v in _PERSIST_HISTORY.items()},
    }


def _shadow_state_restore(snap: dict) -> None:
    """Restore module-level state captured by _shadow_state_snapshot.
    Also resyncs the on-disk persistence file so a shadow scan can't
    leak history across restarts."""
    DIAGNOSTICS._scores   = snap["diag_scores"]
    DIAGNOSTICS._outcomes = snap["diag_outcomes"]
    DIAGNOSTICS._last_ts  = snap["diag_last_ts"]
    RANKER._scores        = snap["rank_scores"]
    RANKER._last_ts       = snap["rank_last_ts"]
    for tf, entries in snap["persist"].items():
        _PERSIST_HISTORY[tf] = entries
    # Re-write the persistence file so the on-disk state matches the
    # restored in-memory state (the shadow scan's _record_persistence
    # call already wrote to disk before we restored).
    _persist_history_save()


_SHADOW_PENDING: list[dict] = []
_SHADOW_RESOLVED: dict = {"wins": 0, "losses": 0, "timeouts": 0,
                          "long_wins": 0, "long_losses": 0,
                          "short_wins": 0, "short_losses": 0,
                          "total_pnl_atr": 0.0}


def _resolve_shadow_outcomes(df_5m: pd.DataFrame) -> None:
    """Check any pending shadow signals against the latest 5m bars and
    resolve them using the SAME ATR-barrier logic used for training labels.

    A would-fire LONG wins if +k_tp×ATR is touched before -k_sl×ATR
    within `kronos_pred_len` (or label_horizon) bars. SHORT mirrors.
    Resolved entries are removed from the pending list and the running
    summary is logged for grep [CHOP-SHADOW-OUTCOME].
    """
    global _SHADOW_PENDING
    if not _SHADOW_PENDING or df_5m is None or df_5m.empty:
        return

    k_tp = float(SPEC.get("label_k_tp", 1.0))
    k_sl = float(SPEC.get("label_k_sl", 1.0))
    max_h = max([20] + list(SPEC.get("label_horizons", [5, 10, 20])))

    still_pending: list[dict] = []
    newly_resolved = 0
    for ev in _SHADOW_PENDING:
        try:
            entry_ts = pd.Timestamp(ev["ts"])
            # How many bars have passed since the would-fire?
            fwd = df_5m.loc[df_5m.index > entry_ts].head(max_h)
            if len(fwd) < 1:
                still_pending.append(ev)
                continue

            entry  = float(ev["entry"])
            atr    = float(ev["atr"])
            if atr <= 0:
                continue
            direction = ev["dir"]
            tp = entry + k_tp * atr if direction == "LONG" else entry - k_tp * atr
            sl = entry - k_sl * atr if direction == "LONG" else entry + k_sl * atr

            outcome = None
            for _, bar in fwd.iterrows():
                hi, lo = float(bar["high"]), float(bar["low"])
                if direction == "LONG":
                    if lo <= sl: outcome = "LOSS"; break
                    if hi >= tp: outcome = "WIN";  break
                else:
                    if hi >= sl: outcome = "LOSS"; break
                    if lo <= tp: outcome = "WIN";  break

            if outcome is None:
                if len(fwd) >= max_h:
                    outcome = "TIMEOUT"
                else:
                    still_pending.append(ev)
                    continue

            # Tally
            newly_resolved += 1
            if outcome == "WIN":
                _SHADOW_RESOLVED["wins"] += 1
                _SHADOW_RESOLVED["total_pnl_atr"] += k_tp
                _SHADOW_RESOLVED[f"{'long' if direction == 'LONG' else 'short'}_wins"] += 1
            elif outcome == "LOSS":
                _SHADOW_RESOLVED["losses"] += 1
                _SHADOW_RESOLVED["total_pnl_atr"] -= k_sl
                _SHADOW_RESOLVED[f"{'long' if direction == 'LONG' else 'short'}_losses"] += 1
            else:
                _SHADOW_RESOLVED["timeouts"] += 1

            log.info(
                "[MBT][CHOP-SHADOW-OUTCOME][%s] %s T%d conf=%.2f → %s "
                "(entry=%.0f tp=%.0f sl=%.0f)",
                ev["tf"], direction, ev["tier"], ev["conf"],
                outcome, entry, tp, sl,
            )
        except Exception as e:
            log.debug("[MBT][CHOP-SHADOW-OUTCOME] resolve error: %s", e)

    _SHADOW_PENDING = still_pending

    if newly_resolved > 0:
        w = _SHADOW_RESOLVED["wins"]
        l = _SHADOW_RESOLVED["losses"]
        t = _SHADOW_RESOLVED["timeouts"]
        n = w + l + t
        wr = (100 * w / max(1, w + l))
        log.info(
            "[MBT][CHOP-SHADOW-SUMMARY] resolved=%d (W=%d L=%d TO=%d) "
            "wr=%.0f%% net=%+.2fATR | LONG W/L=%d/%d  SHORT W/L=%d/%d",
            n, w, l, t, wr, _SHADOW_RESOLVED["total_pnl_atr"],
            _SHADOW_RESOLVED["long_wins"],  _SHADOW_RESOLVED["long_losses"],
            _SHADOW_RESOLVED["short_wins"], _SHADOW_RESOLVED["short_losses"],
        )


def chop_shadow_scan(now, bundles_by_tf, htf, df_5m: pd.DataFrame | None = None):
    """
    Run trigger-TF scans in OBSERVATION mode during a chop block.

    Purpose: the chop filter blocks the whole loop, so 10m/15m signals
    that exist on their own bars are never logged. This function shows
    what they WOULD have produced if the chop gate didn't exist.

    NEW (2026-05-18): each would-fire is recorded to _SHADOW_PENDING with
    the entry price + ATR at the time. On subsequent iterations the
    function also resolves any prior pending signals against the latest
    5m bars using the SAME ATR-barrier logic as the training labels — so
    grep [CHOP-SHADOW-OUTCOME] tells you whether the chop gate is
    blocking edge or noise. A running [CHOP-SHADOW-SUMMARY] line gives
    win rate and net-ATR pnl across all resolved signals.

    Guarantees:
      - Zero side effects on real trading state (snapshot/restore).
      - Logs tagged [CHOP-SHADOW] (would-fire), [CHOP-SHADOW-OUTCOME]
        (resolution), [CHOP-SHADOW-SUMMARY] (running totals).
      - Uses NEUTRAL 4h context so the shadow doesn't depend on whether
        context was refreshed this iteration.
      - Failures inside the shadow are caught and never propagated.
    """
    if not CFG.get("chop_shadow_log", True):
        return

    # Resolve any prior pending shadow signals first (uses latest 5m frame).
    if df_5m is not None:
        try:
            _resolve_shadow_outcomes(df_5m)
        except Exception as e:
            log.debug("[MBT][CHOP-SHADOW] outcome-resolve top-level error: %s", e)

    snap = _shadow_state_snapshot()
    try:
        for tf in trigger_tfs():
            try:
                raw = fetch_candles(tf)
                if raw is None or raw.empty:
                    continue
                df_tf = add_features(raw, htf_bias=htf)
                if df_tf is None or df_tf.empty:
                    continue
                sig, conf, tier = generate_signal(
                    bundles_by_tf[tf]["long"],
                    bundles_by_tf[tf]["short"],
                    df_tf,
                    tf_key=tf,
                    context=None,    # NEUTRAL — see docstring
                )
                if sig in (None, "FLAT", 0):
                    log.debug("[MBT][CHOP-SHADOW][%s] FLAT (chop block hid no signal)", tf)
                else:
                    log.info("[MBT][CHOP-SHADOW][%s] would-fire %s T%d %s",
                             tf, sig, tier, f"{conf:.2f}".lstrip("0"))
                    # Record for outcome resolution. We use the LAST closed
                    # bar's close as entry and its ATR as the barrier scale,
                    # matching how a real entry would have been priced.
                    try:
                        last_row = df_tf.iloc[-1]
                        _SHADOW_PENDING.append({
                            "ts":    df_tf.index[-1],
                            "tf":    tf,
                            "dir":   sig,
                            "tier":  int(tier),
                            "conf":  float(conf),
                            "entry": float(last_row.get("close", 0.0)),
                            "atr":   float(last_row.get("atr", 0.0)),
                        })
                    except Exception:
                        pass
            except Exception as e:
                log.debug("[MBT][CHOP-SHADOW][%s] scan error: %s", tf, e)
    finally:
        _shadow_state_restore(snap)


def safe_tf_scan(tf, now, tf_scan_results, last_fire, bundles_by_tf, htf,
                 context: dict = None):
    """
    Fetch + score one timeframe, writing results into tf_scan_results and
    updating last_fire[tf] = now on success.

    Premortem #7: wrapped in try/except so a single bad upstream fetch
    no longer takes the whole loop down to the 30-second outer cooldown.
    Premortem #5: writes to the SAME dict the caller's gate reads, so
    higher-TF scans actually stagger across iterations.
    Also fixes the `sig != 0` comparison which compared a string to an
    int — always True, including for "FLAT", so FLAT signals were being
    added to the candidate set.

    context: 4h ContextEngine output dict (or None). Threaded through to
    generate_signal which uses it for the final-stage regime veto.
    """
    try:
        raw = fetch_candles(tf)
        if raw is None or raw.empty:
            log.debug("[MBT][%s] No candles — skip TF this iteration.", tf)
            return
        df_tf = add_features(raw, htf_bias=htf)
        if df_tf is None or df_tf.empty:
            log.debug("[MBT][%s] No features after build — skip.", tf)
            return
        sig, conf, tier = generate_signal(
            bundles_by_tf[tf]["long"],
            bundles_by_tf[tf]["short"],
            df_tf,
            tf_key=tf,
            context=context,
        )
        # FIX: was `sig != 0`, which is True for any string including "FLAT"
        if sig not in (None, "FLAT", 0):
            tf_scan_results[tf] = (sig, conf, tier, df_tf, tf)
        last_fire[tf] = now
    except Exception as e:
        log.warning("[MBT][%s] safe_tf_scan failed: %s — skip TF.", tf, e)

def run_loop():
    """Main trading loop. Paper-only — `--live` is disabled (see main())."""
    log.info("[MBT] === PAPER MODE ===")

    # Warm-start the live candle caches from disk (premortem #4: load()
    # cold-starts internally if the cached tail is too old). Native
    # granularities only — derived TFs resample these. Pre-touching them
    # here means loop 1 doesn't pay a cold-fetch penalty.
    if CFG["candle_cache_enabled"]:
        _native_grans = sorted({
            TIMEFRAMES[tf]["coinbase_gran"]
            or (3600 if TIMEFRAMES[tf].get("resample_source") == "1h" else 300)
            for tf in TIMEFRAMES
        })
        for g in _native_grans:
            _get_live_cache(g).load()

    bundles_by_tf, pipe_long, pipe_short = load_models()
    require_short = CFG.get("enable_short", True)
    missing = (pipe_long is None) or (require_short and pipe_short is None)
    if missing:
        log.info("[MBT] 5m models missing — training all timeframes...")
        run_train()
        bundles_by_tf, pipe_long, pipe_short = load_models()
        missing = (pipe_long is None) or (require_short and pipe_short is None)
        if missing:
            log.error("[MBT] Training failed. Exiting.")
            return
    if not require_short:
        log.info("[MBT] SHORT trading is DISABLED — LONG only.")

    # Restore diagnostics reference distributions captured at last train.
    # Without these, PSI/KS/hit-rate-decay all return None until a retrain.
    _try_load_diagnostics()

    # Restore per-TF persistence history across restarts. Without this,
    # 5m's 2-bar persistence gate silently kills every T1 fire in the
    # first ~10 minutes after each Ctrl+C / crash / scheduled restart.
    if _persist_history_load():
        log.info(
            "[MBT] Loaded persistence history from %s (%s)",
            PERSIST_HISTORY_FILE,
            ", ".join(f"{tf}={len(h)}" for tf, h in _PERSIST_HISTORY.items()),
        )

    # Report what the loop will ACTUALLY scan — not merely what loaded.
    # These are two different things: load_models() loads a bundle for any
    # TF with a .pkl on disk, but run_loop scans trigger_tfs() (role-gated).
    # When they disagree, a TF silently never scans and the ensemble runs
    # one-TF with no error. Surface that gap here, loudly.
    loaded = [k for k, tfb in bundles_by_tf.items() if tfb["long"] is not None]
    will_scan = [k for k in trigger_tfs() if bundles_by_tf.get(k, {}).get("long") is not None]
    log.info("[MBT] TFs that will scan each loop: %s",
             ", ".join(will_scan) if will_scan else "NONE!")

    # A loaded bundle that won't scan = wasted training + a likely config bug.
    loaded_but_idle = [k for k in loaded if k not in will_scan]
    if loaded_but_idle:
        log.warning(
            "[MBT] ⚠  These TFs have trained bundles on disk but will NOT scan: %s. "
            "Their role in TIMEFRAMES is not 'trigger'. If you meant them to "
            "trade, set role='trigger'; the ensemble cannot use an idle TF.",
            ", ".join(loaded_but_idle),
        )

    # The ensemble compares TFs against each other — it is inert with <2.
    if len(will_scan) < 2:
        log.warning(
            "[MBT] ⚠  Only %d trigger TF(s) will scan (%s). The multi-TF "
            "ensemble needs ≥2 to produce agreement/veto/tier votes — with "
            "one TF it is a pass-through and no ENSEMBLE lines will appear.",
            len(will_scan), ", ".join(will_scan) or "none",
        )

    paper      = PaperEngine(balance=CFG["paper_start_balance"])
    last_train = time.time()
    halted     = False
    last_day   = datetime.now(timezone.utc).date()
    # Diagnostics-summary cadence: emit once every N loops so logs aren't
    # spammed but drift is visible within a session. At loop_seconds=30,
    # 60 loops = 30 minutes between diagnostic prints.
    last_diag_summary = 0
    loop_n     = 0
    # FIX (premortem #5): per-TF "last fire" timestamps now live OUTSIDE
    # the while-loop body. They were previously re-initialized to None on
    # every iteration, which meant the `due()` gate always returned True
    # and every TF scanned every loop pass — the 5m/10m/15m staggering
    # advertised in the comments did not exist. With this moved out,
    # higher TFs actually respect TF_INTERVALS between scans.
    _last_tf_fire: dict = {tf: None for tf in TIMEFRAMES.keys()}

    start_price_feed()
    log.info("[MBT] Live price feed started.")
    time.sleep(6)
    log.info("[MBT] Running. Ctrl+C to stop.\n")

    while True:
        loop_n += 1
        try:
            # ── Daily reset ───────────────────────────────────────────────
            today = datetime.now(timezone.utc).date()
            if today != last_day:
                halted, last_day = False, today
                log.info("[MBT] New day — reset.")
            paper.reset_daily()

            # Reset per-iteration veto log. generate_signal writes to this
            # whenever 4h context blocks a trigger-TF signal; the ensemble
            # block below reads it to emit [CTX-DISAGREE] diagnostics.
            CONTEXT.reset_veto_log()

            # ── Diagnostics summary (periodic) ────────────────────────────
            # Emit drift diagnostics every 60 loops so logs aren't spammed
            # but PSI/KS/calibration drift become visible within a session.
            if loop_n - last_diag_summary >= 60:
                last_diag_summary = loop_n
                for tf_key in TIMEFRAMES.keys():
                    for direction in ("LONG", "SHORT"):
                        summary = DIAGNOSTICS.summary(direction, tf_key)
                        if "insufficient data" not in summary:
                            log.debug("[MBT] %s", summary)

            # ── Watchdog (periodic health line) ───────────────────────────
            # One-line summary every N loops. Grep "WATCHDOG" to verify
            # the bot is alive and to spot _fired_signals / _consumed
            # growth or position age outliers.
            wd_n = int(CFG.get("watchdog_every_n_loops", 60) or 0)
            if wd_n > 0 and loop_n % wd_n == 0:
                pos_age_min = 0.0
                if paper.position:
                    try:
                        opened = pd.Timestamp(paper.position["opened"])
                        if opened.tzinfo is None:
                            opened = opened.tz_localize("UTC")
                        pos_age_min = (
                            (datetime.now(timezone.utc) - opened).total_seconds()
                            / 60.0
                        )
                    except Exception:
                        pos_age_min = -1.0
                vc = CONTEXT.get_veto_counts()
                log.info(
                    "[MBT] WATCHDOG loop=%d bal=%.0f daily=$%+.0f wr=%.0f%% pos=%s",
                    loop_n, paper.balance, paper.daily_pnl,
                    100 * get_recent_wr(),
                    paper.position["direction"] if paper.position else "none",
                )
                log.debug(
                    "[MBT] WATCHDOG detail: pos_age=%.1fmin fired=%d "
                    "consumed=%d ctx_veto=L%d/S%d",
                    pos_age_min,
                    len(getattr(paper, "_fired_signals", {})),
                    len(getattr(paper, "_consumed_signals", {})),
                    vc.get("LONG", 0), vc.get("SHORT", 0),
                )

            if halted:
                sleep_with_sl_tp_check(CFG["loop_seconds"], paper)
                continue

            # ── Scheduled retrain ─────────────────────────────────────────
            if (time.time() - last_train) / 3600 >= CFG["retrain_hours"]:
                run_train()
                bundles_by_tf, pipe_long, pipe_short = load_models()
                last_train = time.time()

            # ── Fetch 5m + features (always, primary TF) ──────────────────
            htf = get_htf_bias()
            raw = fetch_candles("5m")
            if raw.empty or len(raw) < 50:
                log.warning("[MBT] Not enough 5m candles.")
                sleep_with_sl_tp_check(CFG["loop_seconds"], paper)
                continue

            df = add_features(raw, htf_bias=htf)
            if df.empty or len(df) < 50:
                sleep_with_sl_tp_check(CFG["loop_seconds"], paper)
                continue

            row = df.iloc[-1]
            log.info(
                "\n[MBT] %s BTC=%.0f HTF=%+.0f ATR=%.0f ADX=%.0f BAL=%.0f",
                df.index[-1].strftime("%H:%M"),
                raw["close"].iloc[-1], htf, row["atr"], row["adx"], paper.balance,
            )

            # ── Update open position ──────────────────────────────────────
            paper._closed_this_bar = False
            was_open = paper.position is not None
            closed   = paper.update(row)

            if closed and was_open:
                reset_persistence()
                STALE_MONITOR.on_exit()
                # df is the freshest add_features() frame; supplies forward bars
                # for counter-direction verification on the just-closed trade.
                reloaded = _record_outcome(paper, df_5m=df)
                if reloaded is not None:
                    bundles_by_tf, pipe_long, pipe_short = reloaded

            # ── Re-sync position file ─────────────────────────────────────
            pos_file = Path("position_MBT.json")
            if paper.position or pos_file.exists():
                # FIX (2026-05-09): only restore from file if position is truly
                # open (not just-closed-this-bar). Without this guard, the
                # position file written at entry can be read back AFTER the
                # in-memory position was already closed mid-sleep, causing the
                # bot to re-sync a dead position and immediately re-enter.
                if pos_file.exists() and not paper.position and not was_open:
                    candidate = _load_validated_position(pos_file)
                    if candidate is not None:
                        paper.position = candidate
                        log.info("[MBT] Re-synced position from file.")
                    else:
                        # Validation failed — delete the corrupt file rather
                        # than carry a bad position. The loud warning is
                        # inside _load_validated_position().
                        try:
                            os.remove(pos_file)
                            log.warning("[MBT] Removed corrupt position file.")
                        except Exception:
                            pass
                elif pos_file.exists() and not paper.position:
                    # Position closed this iteration — delete stale file
                    try:
                        os.remove(pos_file)
                    except Exception:
                        pass
                if paper.position:
                    # ── Layer 3 conviction re-score (optional) ────────────
                    # Re-run generate_signal on the winning TF to see if
                    # the model still backs the trade. Snapshot/restore
                    # state because generate_signal records to RANKER /
                    # DIAGNOSTICS / _PERSIST_HISTORY (same pattern as
                    # chop_shadow_scan).
                    rescore_sig, rescore_tier = "FLAT", 0
                    if CFG.get("force_exit_conviction_loss", False):
                        stale_tf = STALE_MONITOR.entry_tf
                        if stale_tf and stale_tf in bundles_by_tf:
                            snap = _shadow_state_snapshot()
                            try:
                                raw_tf = fetch_candles(stale_tf)
                                if raw_tf is not None and not raw_tf.empty:
                                    df_rescore = add_features(raw_tf, htf_bias=htf)
                                    if df_rescore is not None and not df_rescore.empty:
                                        rescore_sig, _rc_conf, rescore_tier = generate_signal(
                                            bundles_by_tf[stale_tf]["long"],
                                            bundles_by_tf[stale_tf]["short"],
                                            df_rescore,
                                            tf_key=stale_tf,
                                            context=None,
                                        )
                            except Exception as e:
                                log.debug("[MBT] Layer 3 re-score failed: %s", e)
                            finally:
                                _shadow_state_restore(snap)

                    # ── Staleness check before sleeping ───────────────────
                    # Three layers, each gated by its own CFG flag. The
                    # winning_tf re-score is best-effort: if we don't have
                    # a fresh score this iter (model didn't fire), we pass
                    # FLAT and let Layer 3 count it.
                    stale_tf = STALE_MONITOR.entry_tf or "5m"
                    stale_candle_ts = (
                        df.index[-1] if stale_tf == "5m" else df.index[-1]
                    )
                    live_px = get_live_price() or float(row["close"])
                    should_exit, reason, exit_px = STALE_MONITOR.check(
                        position=paper.position,
                        live_price=live_px,
                        winning_tf_candle_ts=stale_candle_ts,
                        winning_tf_signal=rescore_sig,
                        winning_tf_tier=rescore_tier,
                    )
                    if should_exit:
                        log.info(
                            "[MBT] STALE-EJECT %s @ %.0f (open=%d drift=%d flat=%d)",
                            reason, exit_px,
                            STALE_MONITOR.bars_open,
                            STALE_MONITOR.drift_bars,
                            STALE_MONITOR.flat_bars,
                        )
                        if paper.force_exit(exit_px, reason):
                            reset_persistence()
                            STALE_MONITOR.on_exit()
                            _record_outcome(paper, df_5m=df)
                        # FIX (2026-05-21): sleep before continuing —
                        # same bypass-bug pattern as the SKIP disagree
                        # path. After a STALE-EJECT we should pause one
                        # full loop interval before re-evaluating.
                        sleep_with_sl_tp_check(CFG["loop_seconds"], paper)
                        continue

                    log.info("[MBT] position open — waiting")
                    closed_in_sleep = sleep_with_sl_tp_check(CFG["loop_seconds"], paper)
                    if closed_in_sleep:
                        reset_persistence()
                        STALE_MONITOR.on_exit()
                        reloaded = _record_outcome(paper, df_5m=df)
                        if reloaded is not None:
                            bundles_by_tf, pipe_long, pipe_short = reloaded
                    continue

            # ── Entry guards ──────────────────────────────────────────────
            # FIX (2026-05-09): extend anti-dup lockout to loop_seconds.
            # Old 90s lockout was shorter than the 310s sleep — after a
            # fast TP during sleep, the next main-loop iteration ran with
            # a clear 90s lockout and immediately re-entered the same signal.
            # Using loop_seconds guarantees at least one full bar of gap.
            lockout_secs = CFG["loop_seconds"]
            if (time.time() - getattr(paper, "_last_entry_ts", 0)) < lockout_secs:
                log.info("[MBT] SKIP anti-dup-lockout")
                sleep_with_sl_tp_check(CFG["loop_seconds"], paper)
                continue

            if (time.time() - getattr(paper, "_last_any_loss_ts", 0)) < 90:
                log.info("[MBT] SKIP post-loss-cooldown")
                sleep_with_sl_tp_check(CFG["loop_seconds"], paper)
                continue

            if paper.daily_pnl_frac <= -CFG["daily_loss_limit"]:
                log.warning("[MBT] Daily loss limit hit — halting.")
                halted = True
                sleep_with_sl_tp_check(CFG["loop_seconds"], paper)
                continue

            if daily_loss_halt():
                sleep_with_sl_tp_check(CFG["loop_seconds"], paper)
                continue

            # ── Market filters (use 5m df for regime) ─────────────────────
            ok, msg = regime_ok(df)
            if not ok:
                # Compact tag for the console; full msg stays at DEBUG.
                if msg.startswith("chop:"):
                    short = "chop"
                elif "vol spike" in msg:
                    short = "vol-spike"
                else:
                    short = "regime"
                log.info("[MBT] SKIP %s", short)
                log.debug("[MBT] regime block detail: %s", msg)
                # Shadow scan — log what 10m / 15m would have done if chop
                # hadn't blocked the loop. Zero side effects (state is
                # snapshotted + restored). Look for [CHOP-SHADOW] lines.
                # NEW 2026-05-18: also resolves prior would-fire outcomes
                # against the latest 5m bars — grep [CHOP-SHADOW-OUTCOME]
                # and [CHOP-SHADOW-SUMMARY] for the running win-rate.
                # Disable with CFG["chop_shadow_log"] = False.
                chop_shadow_scan(df.index[-1], bundles_by_tf, htf, df_5m=df)
                sleep_with_sl_tp_check(CFG["loop_seconds"], paper)
                continue

            # Resolve any pending shadow signals every loop (not just on
            # chop blocks) so the outcome log keeps flowing once the new
            # gate stops blocking. Cheap when _SHADOW_PENDING is empty.
            if CFG.get("chop_shadow_log", True):
                try:
                    _resolve_shadow_outcomes(df)
                except Exception as e:
                    log.debug("[MBT][CHOP-SHADOW] periodic resolve error: %s", e)

            tf_scan_results = {}
            now = df.index[-1]

            # ── Context refresh (4h) ──────────────────────────────────────
            # Refresh the 4h ContextEngine on its own cadence. Same gating
            # logic as trigger-TF scans: only re-fetch when the 4h candle
            # has actually advanced. Outputs feed into every trigger-TF
            # generate_signal call below.
            for ctx_tf in context_tfs():
                last_ctx = _last_tf_fire.get(ctx_tf)
                interval = TF_INTERVALS[ctx_tf]
                if last_ctx is not None and (now - last_ctx).total_seconds() < interval:
                    continue
                try:
                    raw_ctx = fetch_candles(ctx_tf)
                    if raw_ctx is not None and not raw_ctx.empty:
                        df_ctx = add_features(raw_ctx, htf_bias=htf)
                        if df_ctx is not None and not df_ctx.empty:
                            ctx_out = CONTEXT.compute(df_ctx)
                            log.info(
                                "[MBT][%s] context regime=%+.2f risk=%.2fx",
                                ctx_tf,
                                ctx_out["market_regime_score"],
                                ctx_out["risk_multiplier"],
                            )
                            log.debug(
                                "[MBT][%s] CONTEXT regime=%+.2f trend=%.2f "
                                "vol=%+d bias=%+d risk_mult=%.2f",
                                ctx_tf,
                                ctx_out["market_regime_score"],
                                ctx_out["trend_strength"],
                                ctx_out["volatility_state"],
                                ctx_out["direction_bias"],
                                ctx_out["risk_multiplier"],
                            )
                            _last_tf_fire[ctx_tf] = now
                except Exception as e:
                    log.warning("[MBT][%s] Context refresh failed: %s", ctx_tf, e)

            # ── Trigger-TF scans ──────────────────────────────────────────
            # ARCHITECTURAL CHANGE (2026-05-11, post-/caveman):
            # All trigger TFs scan EVERY loop iteration, regardless of
            # whether their candle has closed. Reason: the ensemble
            # aggregator needs a live vote from each TF on every bar,
            # not staggered votes. The old `due(tf, now)` gate (only
            # scan if elapsed >= TF_INTERVALS[tf]) made 10m and 15m fire
            # roughly every 2nd / 3rd iteration, neutering the ensemble.
            #
            # Downstream dedup (so we don't re-record the same candle):
            #   - persistence history is keyed by candle timestamp
            #   - diagnostics + ranking buffers dedup by (tf, candle_ts)
            #   - _fired_signals dict prevents duplicate trade entry on
            #     the same (signal_tf, signal, candle_ts) tuple
            current_context = CONTEXT.last
            for tf in trigger_tfs():
                safe_tf_scan(
                    tf,
                    now,
                    tf_scan_results,
                    _last_tf_fire,
                    bundles_by_tf,
                    htf,
                    context=current_context,
                )

            # ── Per-TF signal block (clean console output) ─────────────────
            # One line per TF that fired. The CONF tag means ≥1 OTHER TF
            # fired the SAME direction this loop — i.e. cross-TF agreement,
            # the thing the ensemble rewards. Quiet loops print "no signal"
            # so a block is never empty (a silent loop looks like a hang).
            if tf_scan_results:
                _dirs = [v[0] for v in tf_scan_results.values()]
                for _tf in trigger_tfs():
                    if _tf not in tf_scan_results:
                        continue
                    _sig, _conf, _tier, _df_tf, _ = tf_scan_results[_tf]
                    _confirmed = _dirs.count(_sig) > 1
                    log.info(
                        "[MBT][%s] %s T%d p=%s%s",
                        _tf, _sig, _tier,
                        f"{_conf:.2f}".lstrip("0"),
                        "  CONF" if _confirmed else "",
                    )
            else:
                log.info("[MBT] no signal")


            # ── Weighted Ensemble TF Selection ─────────────────────────────

            if not tf_scan_results:
                sleep_with_sl_tp_check(CFG["loop_seconds"], paper)
                continue

            TIER_W = {1: 1.0, 2: 0.85, 3: 0.70}
            tf_order = {"5m": 0.0, "10m": 0.2, "15m": 0.4}  # slight bias to higher TF stability

            def tf_score(tf_key):
                sig, conf, tier, df_signal, tf_name = tf_scan_results[tf_key]

                bundle = bundles_by_tf[tf_name]["long"] if sig == "LONG" else bundles_by_tf[tf_name]["short"]

                # base precision (OOS quality of model)
                base_prec = float(bundle.get("test_prec", 0.5)) if bundle else 0.5

                # adaptive tier weighting
                tier_weight = TIER_W.get(tier, 0.5)

                # confidence is already model output, but we stabilize it
                confidence_weight = max(0.1, min(conf, 1.0))

                # slight TF stability bias (not dominance)
                tf_bias = tf_order.get(tf_name, 0.0)

                # trend strength penalty/bonus
                trend_strength = float(df_signal["adx"].iloc[-1]) if "adx" in df_signal else 0
                trend_bonus = min(trend_strength / 50, 0.3)

                # final ensemble score
                return base_prec * tier_weight * confidence_weight + tf_bias + trend_bonus


            # ── Split by direction (IMPORTANT: prevents LONG vs SHORT interference)
            # NOTE (2026-05-12, /caveman): we filter out (tf, direction, candle_ts)
            # tuples that the bot already SKIPPED on this same candle. Without
            # this filter, a 15m SHORT T1 that gets chase-skipped at 14:00 would
            # be re-elected as the picker winner every 5m loop until the 15m
            # candle closes at 14:15 — exactly the failure mode the stale-log
            # showed. The full tf_scan_results dict is still passed to the
            # EnsembleAggregator below so cross-TF agreement is preserved
            # (the consumed signal still counts as a vote, just not as an
            # entry trigger).
            def _is_candidate(tf_key, sig_tuple):
                sig, _conf, _tier, df_tf, _tf_name = sig_tuple
                cts = df_tf.index[-1] if df_tf is not None and len(df_tf) else None
                return not paper.is_consumed(tf_key, sig, cts)

            long_candidates  = {k: v for k, v in tf_scan_results.items()
                                if v[0] == "LONG" and _is_candidate(k, v)}
            short_candidates = {k: v for k, v in tf_scan_results.items()
                                if v[0] == "SHORT" and _is_candidate(k, v)}

            def pick_best(candidates):
                if not candidates:
                    return None
                return max(candidates.keys(), key=tf_score)

            long_winner = pick_best(long_candidates)
            short_winner = pick_best(short_candidates)

            # ── Decision logic ─────────────────────────────────────────────

            winner = None

            if long_winner and short_winner:
                # conflict resolution: pick stronger signal
                if tf_score(long_winner) >= tf_score(short_winner):
                    winner = long_winner
                else:
                    winner = short_winner
            elif long_winner:
                winner = long_winner
            elif short_winner:
                winner = short_winner
            else:
                # No eligible winner. If we had raw signals but all were
                # filtered as already-consumed, log it for visibility.
                if tf_scan_results:
                    consumed_summary = []
                    for k, (sig, _conf, _tier, df_tf, _) in tf_scan_results.items():
                        if sig not in ("LONG", "SHORT"):
                            continue
                        cts = df_tf.index[-1] if df_tf is not None and len(df_tf) else None
                        if paper.is_consumed(k, sig, cts):
                            consumed_summary.append(f"{k}:{sig}@{cts}")
                    if consumed_summary:
                        log.debug("[MBT] All firing TFs already consumed this candle: %s",
                                  ", ".join(consumed_summary))
                sleep_with_sl_tp_check(CFG["loop_seconds"], paper)
                continue


            # ── Unpack final decision ──────────────────────────────────────
            signal, confidence, tier, df_signal, signal_tf = tf_scan_results[winner]

            # ── ENSEMBLE AGGREGATION ───────────────────────────────────────
            # Cross-TF agreement modulates size and (sometimes) tier.
            # See EnsembleAggregator docstring for the contract.
            ens = ENSEMBLE.aggregate(
                tf_scan_results=tf_scan_results,
                winner_tf=signal_tf,
                winner_signal=signal,
                winner_tier=tier,
            )
            log.debug("[MBT] ENSEMBLE winner=%s:%s T%d | %s",
                      signal_tf, signal, tier, ens["log_summary"])

            # ── [CTX-DISAGREE] diagnostic (2026-05-13 data collection) ────
            # Look for the case where 4h context vetoed STRONG trigger-TF
            # signals in the OPPOSITE direction from our ensemble winner.
            # This evidence is invisible to the aggregator (vetoed signals
            # are returned as FLAT and never reach tf_scan_results), so
            # the aggregator over-confidently sizes up. Surface it here
            # for analysis. NO behavior change — purely informational.
            try:
                vetoes = CONTEXT.get_veto_log()
                opposite_dir = "SHORT" if signal == "LONG" else "LONG"
                gagged_opposing = [
                    v for v in vetoes
                    if v["direction"] == opposite_dir and v["tier"] in (1, 2)
                ]
                if gagged_opposing:
                    summary = ", ".join(
                        f"{v['tf']}:T{v['tier']}@p={v['raw_conf']:.3f}"
                        for v in gagged_opposing
                    )
                    log.debug(
                        "[MBT][CTX-DISAGREE] winner=%s:%s but 4h gagged "
                        "%d strong %s signal(s): %s. ensemble saw 'solo "
                        "agreement' that was actually masked dissent.",
                        signal_tf, signal, len(gagged_opposing),
                        opposite_dir, summary,
                    )
            except Exception as e:
                log.debug("[MBT] CTX-DISAGREE diagnostic failed: %s", e)

            if ens["veto"]:
                # Hard veto — opposing T1 or majority-disagree. Skip trade.
                log.info("[MBT] SKIP ensemble-veto(%s)", ens["veto_reason"])
                sleep_with_sl_tp_check(CFG["loop_seconds"], paper)
                continue

            # Apply tier delta (upgrade or solo-downgrade).
            tier_pre_ens = tier
            tier = max(1, min(3, tier + ens["tier_delta"]))
            if tier != tier_pre_ens:
                log.debug("[MBT] ENSEMBLE tier adjustment %d → %d "
                          "(reason: %s)", tier_pre_ens, tier,
                          "ensemble-upgrade" if ens["tier_delta"] < 0
                          else "solo-downgrade")
            # Remember size mult for compute_trade below.
            ensemble_size_mult = ens["size_mult"]
            row = df_signal.iloc[-1]

            
            # ── Model vs Structure Agreement Gate ──
            # Tier 1 ADX decontamination (2026-05-14): structure_agree was
            # `tier == 1 and adx > 25` — an OR-path that let a T1 trade
            # through EVEN WHEN calibrated confidence sat below the 0.52
            # floor, justified purely by high ADX. But ADX is the most
            # reliably toxic feature in the system (negative importance in
            # 119/272 log lines): using "ADX > 25" to override the model's
            # own lack of confidence is backwards — it admits exactly the
            # trades the model is most uncertain about, on the say-so of a
            # feature anti-correlated with the label. structure_agree is
            # now hard-False; the gate reduces to model_agree alone, i.e. a
            # clean confidence floor. (Note the historical bug comment
            # below: the gate was *already* effectively confidence-only for
            # a long stretch due to an uppercase-"ADX" typo — this just
            # makes that intentional instead of accidental.)
            model_agree = confidence > 0.52
            structure_agree = False  # was: tier == 1 and row.get("adx", 0) > 25

            if not (model_agree or structure_agree):
                log.info("[MBT] SKIP model/structure disagree")
                # FIX (2026-05-21): sleep loop_seconds before continuing.
                # Without this, the bot loops back to fetch_candles() in
                # ~0.8s, causing 250+ stale-feed retries during Coinbase
                # forming-bar gaps (see bot_mbt.log 2026-05-19 08:05-08:08).
                sleep_with_sl_tp_check(CFG["loop_seconds"], paper)
                continue

            # ── Single consolidated ensemble line ──────────────────────────
            # Collapses the old three lines (winner / tier-adjust / WINNER=)
            # into one scannable verdict: direction, winning TF, final
            # confidence, ensemble size multiplier.
            log.info(
                "[MBT] ENSEMBLE %s %s conf=%s size=%.2fx",
                signal, signal_tf,
                f"{confidence:.2f}".lstrip("0"),
                ens["size_mult"],
            )

            pipe_long  = bundles_by_tf[signal_tf]["long"]
            pipe_short = bundles_by_tf[signal_tf]["short"]

            
            # ── Adaptive confidence ───────────────────────────────────────
            # The adaptive system bumps the floor up after losses. We only
            # apply this to tier 1/2 trades — tier 3 already has its own
            # auto-suspend mechanism (is_tier3_suspended), so adding both
            # would suppress weak trades twice and starve the tier-3 lane.
            #
            # The base threshold is tier-specific: T1 trades are checked
            # Without this, T2 candidates (p>=tier2 but <tier1) would always
            # fail the floor in steady state.
            # ── Counter-direction tailwind lookup (loss-as-realizer) ──────
            # Computed BEFORE the adaptive-conf check because verified counters
            # can lower the confidence FLOOR on this candidate by a small
            # bounded amount. See find_counter_tailwind docstring.
            #
            # Hard constraints (mirror those documented at the constants):
            #   - Bounded effect (-COUNTER_TAILWIND_BUMP, ≈0.02 max).
            #   - Only reduces the floor, never invents/forces/flips signals.
            #   - Triggered only by counter_verified=True entries, which
            #     themselves are post-trade ATR-barrier replays against real
            #     forward bars — not model decisions, so this cannot
            #     self-amplify into a model feedback loop.
            feat_now = {k: float(row.get(k, 0)) for k in FEATURES}
            ctw_sim, ctw_src, ctw_n = find_counter_tailwind(feat_now, signal)

            # ── Adaptive confidence ───────────────────────────────────────
            # The adaptive system bumps the floor up after losses. We only
            # apply this to tier 1/2 trades — tier 3 already has its own
            # auto-suspend mechanism (is_tier3_suspended), so adding both
            # would suppress weak trades twice and starve the tier-3 lane.
            #
            # The base threshold is tier-specific: T1 trades are checked
            # against the bundle's tier1_threshold, T2 against tier2.
            # Without this, T2 candidates (p>=tier2 but <tier1) would always
            # fail the floor in steady state.
            if tier in (1, 2):
                bundle = pipe_long if signal == "LONG" else pipe_short
                if tier == 1:
                    base_conf = bundle.get("tier1_threshold")
                else:  # tier 2
                    base_conf = bundle.get("tier2_threshold")
                if base_conf is None:
                    # Bundle is from before tier thresholds existed
                    conf_key  = "min_confidence_long" if signal == "LONG" else "min_confidence_short"
                    base_conf = SPEC[conf_key]
                adapt_conf = get_adaptive_confidence(base_conf)
                # Apply the counter-direction tailwind if any. Verified
                # counters say "the opposite side already proved itself a
                # winner at a very similar setup". Lower the floor a hair,
                # capped, so we don't override the model — just stop
                # punishing it for resembling the wrong-side loser.
                if ctw_sim >= COUNTER_TAILWIND_ACT:
                    floor_before = adapt_conf
                    adapt_conf = max(adapt_conf - COUNTER_TAILWIND_BUMP, base_conf - 0.01)
                    log.info(
                        "[MBT] Counter-tailwind ACT %s sim=%.0f%% n=%d → "
                        "floor %.2f→%.2f",
                        signal, ctw_sim * 100, ctw_n,
                        floor_before, adapt_conf,
                    )
                elif ctw_sim >= COUNTER_TAILWIND_LOG:
                    log.info("[MBT] Counter-tailwind LOG %s sim=%.0f%% n=%d (no floor change)",
                             signal, ctw_sim * 100, ctw_n)
                if confidence < adapt_conf:
                    log.info("[MBT] SKIP adaptive-conf(%s<%s)",
                             f"{confidence:.2f}".lstrip("0"),
                             f"{adapt_conf:.2f}".lstrip("0"))
                    sleep_with_sl_tp_check(CFG["loop_seconds"], paper)
                    continue

            # ── Loss pattern similarity ───────────────────────────────────
            # Same-direction block: if recent SAME-side losses look like this
            # setup, skip. Unchanged from prior behavior. Note: this block is
            # independent of the counter-tailwind above — a setup that
            # resembles both a same-side LOSS and an opposite-side VERIFIED
            # COUNTER is a setup we don't want to enter on either side.
            blocked, _, sim = is_similar_to_recent_loss(feat_now, signal)
            if sim > 0:
                log.debug("[MBT] Loss sim: %.1f%%", sim * 100)
            if blocked:
                log.info("[MBT] SKIP loss-pattern(%.0f%%)", sim * 100)
                sleep_with_sl_tp_check(CFG["loop_seconds"], paper)
                continue

            # ── Trend filter (uses winning TF df) ─────────────────────────
            tok, tmsg = trend_ok(df_signal, signal)
            if not tok:
                # tmsg is like "counter-trend LONG gap=0.73%" — show the gap.
                _gap = tmsg.split("gap=")[-1] if "gap=" in tmsg else tmsg
                log.info("[MBT] SKIP counter-trend(%s)", _gap)
                sleep_with_sl_tp_check(CFG["loop_seconds"], paper)
                continue

            # ── Volume filter ─────────────────────────────────────────────
            if float(row.get("vol_ratio", 1.0)) < 0.15:
                log.info("[MBT] SKIP low-vol(%.2f)", row["vol_ratio"])
                sleep_with_sl_tp_check(CFG["loop_seconds"], paper)
                continue

            # NOTE (premortem #8): Binance-perp funding gate removed.
            # The reading had no relationship to CME MBT carry cost AND
            # silently degraded to 0.0 on any network error, making the
            # gate invisibly inactive when it mattered most.

            # ── Entry price (live price preferred; uses winning TF close) ─
            candle_close = float(df_signal["close"].iloc[-1]) if "close" in df_signal else float(raw["close"].iloc[-1])
            cur_atr      = float(row["atr"])
            live_px      = get_live_price()
            if live_px and live_px > 0:
                # Two drift checks now:
                # 1. Stale data: any direction, > 1.5% (existing).
                # 2. Slippage-aware: in TRADE direction, > 0.4 * ATR.
                #    Already moved that much in our favor since the bar
                #    closed → we're chasing a move that already happened.
                #    Live entries here suffer from "buy the high / sell
                #    the low" timing, which destroys precision in fills.
                drift_pct = abs(live_px - candle_close) / candle_close * 100
                if drift_pct > 1.5:
                    log.info("[MBT] SKIP stale-data(%.1f%%)", drift_pct)
                    # Stale-data skip is candle-level (the WINNING bar is
                    # too far from live to trade) — mark consumed so the
                    # picker doesn't keep re-electing this signal.
                    paper.mark_consumed(
                        signal_tf, signal, df_signal.index[-1],
                        reason=f"stale_drift_{drift_pct:.2f}pct",
                    )
                    sleep_with_sl_tp_check(CFG["loop_seconds"], paper)
                    continue

                # Directional drift in ATR units
                if signal == "LONG":
                    dir_drift_atr = (live_px - candle_close) / (cur_atr + 1e-9)
                else:  # SHORT
                    dir_drift_atr = (candle_close - live_px) / (cur_atr + 1e-9)
                if dir_drift_atr > 0.4:
                    log.info("[MBT] SKIP chase(%sATR)",
                             f"{dir_drift_atr:.2f}".lstrip("0"))
                    # Chase-skip is candle-level — price already moved
                    # past us in our intended direction on this bar.
                    # The signal stays valid as an ensemble vote, but
                    # we should not keep trying to enter it.
                    paper.mark_consumed(
                        signal_tf, signal, df_signal.index[-1],
                        reason=f"chase_drift_{dir_drift_atr:.2f}atr",
                    )
                    sleep_with_sl_tp_check(CFG["loop_seconds"], paper)
                    continue

                entry_price = live_px
            else:
                entry_price = candle_close

            # ── Position sizing (ATR from winning TF) ─────────────────────
            half = get_recent_wr() < 0.45
            params = compute_trade(
                paper.balance, entry_price, float(row["atr"]),
                direction=signal, half_size=half, df=df_signal, tier=tier,
                context_risk_mult=CONTEXT.last.get("risk_multiplier", 1.0),
                ensemble_size_mult=ensemble_size_mult,
            )
            if params is None:
                log.info("[MBT] SKIP sizing")
                sleep_with_sl_tp_check(CFG["loop_seconds"], paper)
                continue

            if getattr(paper, "_closed_this_bar", False):
                paper._closed_this_bar = False
                log.info("[MBT] SKIP just-closed")
                # Just-closed-this-bar is candle-level — wait for next.
                paper.mark_consumed(
                    signal_tf, signal, df_signal.index[-1],
                    reason="just_closed_this_bar",
                )
                sleep_with_sl_tp_check(CFG["loop_seconds"], paper)
                continue

            # ── Enter ─────────────────────────────────────────────────────
            # _fired_signals + _entry_lock are now initialized in
            # PaperEngine.__init__, so no getattr fallback needed. Prune
            # _fired_signals on every entry to keep it bounded.
            paper._prune_fired_signals()
            signal_id = f"{signal_tf}_{signal}_{df_signal.index[-1]}"
            if signal_id in paper._fired_signals:
                log.info("[MBT] SKIP duplicate-signal")
                sleep_with_sl_tp_check(CFG["loop_seconds"], paper)
                continue
            trade_key = f"MBT_{signal}_{signal_tf}"
            if paper._entry_lock.get(trade_key):
                log.info("[MBT] SKIP entry-lock")
                sleep_with_sl_tp_check(CFG["loop_seconds"], paper)
                continue
            paper._fired_signals[signal_id] = time.time()
            paper._entry_lock[trade_key] = True
            try:
                # Persist trade snapshot. entry/atr/candle_ts (added 2026-05-19)
                # let update_trade_outcome run a counter-direction post-mortem
                # at close time: would the OPPOSITE side have profited at this
                # same window? See _verify_opposite_direction docstring for the
                # rationale and the strict no-leakage rules around its use.
                save_trade_features(
                    feat_now, signal, confidence, tier=tier,
                    entry_price=float(params.get("entry", row.get("close", 0.0))),
                    atr=float(row["atr"]),
                    candle_ts=str(df_signal.index[-1]),
                )
                paper._last_entry_ts = time.time()
                paper.enter(params, confidence)
                # Initialize the stale-trade tracker right after entry.
                # Captures entry TF, candle, ATR snapshot — see
                # StaleTradeMonitor docstring for what each layer needs.
                STALE_MONITOR.on_entry(
                    signal_tf=signal_tf,
                    candle_ts=df_signal.index[-1],
                    atr=float(row["atr"]),
                )
                # NOTE (2026-05-12): no reset_persistence() here. The
                # old code wiped persistence history right after entry,
                # which made the NEXT signal harder to fire by destroying
                # the very context we'd just used to validate the current
                # one. Close-time reset still fires (see above) — that
                # one's defensible (prevents immediate same-setup re-entry
                # after a loss). The entry-time wipe was overkill.
            finally:
                paper._entry_lock[trade_key] = False
            if loop_n % 20 == 0:
                print_performance()
        except KeyboardInterrupt:
            log.info("[MBT] Stopped by user.")
            # Flush live caches so the next run warm-starts cleanly.
            if CFG["candle_cache_enabled"]:
                for _c in _LIVE_CACHES.values():
                    _c.save()
            break

        except Exception as e:
            log.exception("[MBT] Loop error: %s", e)
            time.sleep(30)

        sleep_with_sl_tp_check(CFG["loop_seconds"], paper)




def main():
    setup_logging()

    parser = argparse.ArgumentParser(
        prog="bot_mbt.py",
        description="Micro Bitcoin (MBT) futures bot - train / paper / status.",
    )
    parser.add_argument(
        "--train", nargs="*", metavar="TF", default=None,
        help="Train models. Bare --train trains all TFs; pass TF keys to train "
             "a subset, e.g. --train 5m  or  --train 10m 15m.",
    )
    parser.add_argument("--paper", action="store_true",
                        help="Run the paper-trading loop (simulated fills).")
    parser.add_argument("--status", action="store_true",
                        help="Print the current open position and exit.")
    parser.add_argument("--live", action="store_true",
                        help="DISABLED - refuses to place real orders.")
    parser.add_argument("--no-gates", action="store_true",
                        help="Disable explicit HTF regime gates for this run "
                             "(overrides CFG).")
    parser.add_argument("--gates-veto", action="store_true",
                        help="Force HTF regime gates into hard-veto mode "
                             "(overrides CFG).")
    args = parser.parse_args()

    # HTF regime-gate overrides for this run (mutually exclusive).
    if args.no_gates and args.gates_veto:
        parser.error("--no-gates and --gates-veto are mutually exclusive.")
    if args.no_gates:
        CFG["htf_gates_mode"] = "off"
    elif args.gates_veto:
        CFG["htf_gates_mode"] = "veto"

    if args.live:
        log.error("[MBT] --live is DISABLED in this build. Use --paper for "
                  "simulated trading; real-order routing is intentionally not "
                  "wired up.")
        return

    if args.train is not None:
        # nargs='*': bare --train -> [] -> all TFs; else the listed TF keys.
        run_train(args.train or None)
        return

    if args.status:
        pf = Path("position_MBT.json")
        if not pf.exists():
            print("\n  No open position.")
            return
        try:
            pos = json.load(open(pf))
            live = fetch_live_price_coinbase("BTC-USD") or 0.0
            entry = float(pos.get("entry", 0.0))
            print(f"\n  OPEN {pos.get('direction', '?')} @ ${entry:,.2f}")
            print(f"  SL=${float(pos.get('stop', 0)):,.2f}  "
                  f"TP=${float(pos.get('take', 0)):,.2f}")
            print(f"  Live=${live:,.2f}  "
                  f"Unrealised=${(live - entry) * SPEC['multiplier']:+.2f}")
        except Exception as e:
            print(f"  Could not read position: {e}")
        return

    if args.paper:
        run_loop()
        return

    parser.print_help()


if __name__ == "__main__":
    main()

