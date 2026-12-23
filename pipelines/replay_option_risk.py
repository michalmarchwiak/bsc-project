"""Porównanie prognoz VaR i ES dla zapisanych portfeli, także opcyjnych."""

from __future__ import annotations

import argparse
import copy
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from pf import ROOT, config, universe
from pf.artifacts import write_parquet
from pf.backtest import engine
from pf.backtest.data import holding_sessions
from pf.backtest.risk_tests import kupiec
from pf.models.dependence import fit_model
from pf.models.rvine import pseudo_observations
from pf.options import nav, portfolio
from pf.options.market import fx_log_returns
from pf.portfolio import deterministic_tickers
from pf.sim import scenarios
from pf.sim.scenarios import conditional_block_sampler
from pipelines.backtest import prepare_returns

KEYS = ["model", "strategy", "profile", "variant"]


def exposure(t, target, weights, fund_weights, positions, kappa, market):
    r, sf = market.view(t)
    ww = fund_weights.pivot(index=KEYS, columns="subfund", values="weight").fillna(0).reindex(target.index)
    np.testing.assert_allclose(ww.sum(axis=1), 1, atol=2e-7, rtol=0)
    tickers = list(r.columns.difference(["USDPLN"]))
    x = np.zeros((len(tickers), len(target)))
    legs = {}
    for subfund, ws in weights.groupby("subfund", observed=True):
        W = ww[subfund].to_numpy(dtype=float)
        ticker_weights = ws.pivot_table(index=KEYS, columns="ticker", values="w_sf", aggfunc="sum",
                                        fill_value=0, observed=True)
        ts = list(ticker_weights.columns)
        w = ticker_weights.reindex(target.index, fill_value=0).to_numpy(dtype=float)
        np.testing.assert_allclose(w[W > 1e-10].sum(axis=1), 1, atol=2e-7, rtol=0)
        if subfund.endswith("_OV"):
            D, sublegs = nav._per_ticker(positions.get(subfund[:-3]), ts, kappa)
            scale = np.divide(W, w @ D, out=np.zeros_like(W), where=W > 0)
            for i, subleg in enumerate(sublegs):
                for m, h, call in subleg:
                    key = (ts[i], m, call)
                    if key not in legs:
                        legs[key] = np.zeros(len(target))
                    legs[key] += scale*w[:, i]*h
        else:
            scale = W
        x[[tickers.index(ticker) for ticker in ts], :] += (scale[:, None]*w).T
    return r, sf, target, tickers, x, legs


def loss_paths(G, gross, x, legs):
    paths = G @ x
    if legs:
        payoffs = []
        exposures = []
        for (ticker, m, call), exposure in legs.items():
            g, f = gross[ticker]
            payoffs.append(nav.overlay_payoff(g, [(m, 1.0, call)]) * f)
            exposures.append(exposure)
        paths += np.column_stack(payoffs) @ np.vstack(exposures)
    return 1-paths


def allocation_forecasts(t, r, sf, cfg, bcfg, target, tickers, x, legs):
    """VaR i ES ze scenariuszy, na których model wybierał wagi (benchmarki: ``forecast_model``)."""
    dm = engine.fit_margins_step(t, r, cfg, cache_dir=engine.CACHE_DIR, deterministic=deterministic_tickers(sf))
    active = {k: v for k, v in sf.items() if set(v["tickers"]) & set(dm.assets)}
    source = target.index.get_level_values("model").to_series().replace(engine.BENCH_MODEL, bcfg["forecast_model"])
    names = list(source.unique())
    engine.fit_models_step(dm, cfg, names)
    keep = [i for i, ticker in enumerate(tickers) if ticker in dm.assets]
    cols = [dm.assets.index(tickers[i]) for i in keep]
    out = np.empty((len(target), 2))
    for name in names:
        rows = np.flatnonzero(source.to_numpy() == name)
        sset = engine.simulate_model(dm, name, cfg, bcfg, active)
        own = {key: a[rows] for key, a in legs.items() if np.any(a[rows] > 1e-12)}
        losses = loss_paths(1 + sset.R[:, cols], portfolio.scenario_gross(sset.R, dm.assets), x[np.ix_(keep, rows)], own)
        out[rows] = [scenarios.es_with_se(column, cfg["rebalance"]["es_alpha"])[:2] for column in losses.T]
    return out


def compare(t, forecasts, ticker_weights, fund_weights, positions, kappa, market, local, cfg, bcfg, allocation=None):
    target = forecasts.set_index(KEYS).sort_index()
    r, sf, target, tickers, x, legs = exposure(
        t, target, ticker_weights, fund_weights, positions, kappa, market)
    end, = target.end.unique()
    lag, = target.lag.unique()
    days = holding_sessions(r.index, t, end, int(lag))
    G = np.exp(r.loc[days, tickers].fillna(0).sum(axis=0).to_numpy())[None, :]
    daily_local = local.reindex(index=days, columns=tickers)
    g = np.exp(daily_local.fillna(0).sum(axis=0).to_numpy())[None, :]
    actual = loss_paths(G, {ticker: (g[:, i], G[:, i]/g[:, i])
                        for i, ticker in enumerate(tickers)}, x, legs)[0]
    delta = np.max(np.abs(actual-target.loss))
    if delta > 3e-7:
        raise ValueError(f"{t.date()}: odtworzona strata różni się od archiwum o {delta:.8f}")
    dm = engine.fit_margins_step(t, r, cfg, cache_dir=engine.CACHE_DIR,
                                 deterministic=deterministic_tickers(sf), keep_daily=True)
    daily_u = pseudo_observations(dm.daily_panel.to_numpy())
    model = fit_model("empirical", daily_u, dm.stochastic, cfg)
    active = {k: v for k, v in sf.items() if set(v["tickers"]) & set(dm.assets)}
    controls = scenarios.control_portfolios(dm.assets, active)
    margins = [dm.margins[a] for a in dm.assets]
    rcfg = cfg["rebalance"]
    seed = rcfg["seed"]
    alpha = rcfg["es_alpha"]
    keep = [i for i, ticker in enumerate(tickers) if ticker in dm.assets]
    assert np.abs(x[[i for i in range(len(tickers)) if i not in keep]]).sum() < 1e-9
    sim_tickers = [tickers[i] for i in keep]
    legs = {key: a for key, a in legs.items() if np.any(a > 1e-12)}
    out = target[["date", "end", "sample", "loss", "var", "es", "hit"]].rename(
        columns={s: s+"_old" for s in ("var", "es", "hit")})
    if allocation is not None:
        stats = allocation_forecasts(t, r, sf, *allocation, target, tickers, x, legs)
        out["var_old"], out["es_old"] = stats.T
        out["hit_old"] = out.loss > out.var_old
    volatility = scenarios.trailing_market_volatility(r.loc[dm.daily_panel.index, dm.stochastic])
    elevated = bool(np.isfinite(volatility[-1]) and volatility[-1] >= np.nanquantile(volatility, .80))
    out["high_volatility"] = elevated
    methods = [("blocks1", None)]
    if elevated:
        methods.append(("regime", volatility))
    for label, regime in methods:
        block_sampler = conditional_block_sampler(daily_u, dm.daily_panel.mean(axis=1).to_numpy(),
                                                  5, .20, volatility=regime)
        sset = scenarios.simulate_adaptive(
            margins, model, rcfg["horizon_days"], controls, bcfg["scenarios"], alpha,
            np.random.default_rng(scenarios.model_seed(seed, t)),
            np.random.default_rng(scenarios.model_seed(seed, t, "empirical")),
            skip=int(lag), eps_cap=cfg["margins"].get("sim_eps_cap"), block_sampler=block_sampler,
        )
        gross = portfolio.scenario_gross(sset.R, dm.assets)
        G = 1+sset.R[:, [dm.assets.index(ticker) for ticker in sim_tickers]]
        losses = loss_paths(G, gross, x[keep], legs)
        stats = np.array([scenarios.es_with_se(l, alpha)[:2] for l in losses.T])
        out[f"var_{label}"], out[f"es_{label}"] = stats.T
        out[f"hit_{label}"] = out.loss > out[f"var_{label}"]
    if not elevated:
        for column in ("var", "es", "hit"):
            out[f"{column}_regime"] = out[f"{column}_blocks1"]
    return out.reset_index()


def kupiec_pass_percent(part: pd.DataFrame, method: str, alpha: float, level: float = 0.05) -> float:
    """Odsetek szeregów, dla których test Kupca nie odrzuca poprawnej częstości przekroczeń VaR."""
    p_values = [kupiec(g[f"hit_{method}"].to_numpy(dtype=bool), 1 - alpha)["p_uc"] for _, g in part.groupby(KEYS)]
    return 100 * float(np.mean(np.array(p_values) > level))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="dd3f6223383c")
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--decisions", type=Path)
    parser.add_argument("--fx", type=Path)
    parser.add_argument("--sample", choices=["all", "calibration", "holdout"], default="all")
    parser.add_argument("--dates", nargs="+", type=pd.Timestamp)
    parser.add_argument("--scenarios", type=int, default=10000)
    parser.add_argument("--stored-old", action="store_true",
                        help="metoda 'old' z archiwum (przebiegi sprzed risk_forecast) zamiast ponownej symulacji")
    parser.add_argument("--checkpoint", type=Path, help="katalog na wyniki dat; ponowne uruchomienie je wczytuje")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("risk-replay"))
    args = parser.parse_args()
    if args.scenarios < 40:
        parser.error("--scenarios wymaga co najmniej 40 scenariuszy")

    archive = args.archive or ROOT / "artifacts" / "backtest" / args.run_id
    saved = json.loads((archive / "config.json").read_text(encoding="utf-8"))
    cfg, bcfg, subfunds = saved["models"], saved["backtest"], saved["subfunds"]
    allocation = None if args.stored_old else (copy.deepcopy(cfg), copy.deepcopy(bcfg))
    overlay = dict(bcfg["options_overlay"])
    bcfg["options_overlay"]["enabled"] = False
    cfg["dependence"]["aggregation"]["days"] = 1
    bcfg["scenarios"].update(batch=min(2500, args.scenarios),
                             n_min=args.scenarios, n_max=args.scenarios)
    options = config.load("options")["monthly_overlay"]
    policy = overlay.get("policy") or options["selected"]
    decisions = pd.read_parquet(args.decisions or ROOT / overlay["decisions"])
    decisions = decisions.loc[(decisions.policy == policy) & (
        decisions.variant == "base") & (decisions.h > 0)]
    positions = {t: dict(tuple(g.groupby("subfund"))) for t, g in decisions.groupby("date")}

    returns = prepare_returns(cfg, bcfg, subfunds)
    local_cfg = {**cfg, "returns": {"path": overlay["returns_local"]}}
    local = prepare_returns(local_cfg, bcfg, subfunds)
    if overlay.get("fx_asset"):
        fx = pd.read_csv(args.fx or ROOT / overlay["fx_path"],
                         index_col=0, parse_dates=True).iloc[:, 0].dropna()
        returns = returns.assign(USDPLN=fx_log_returns(fx, returns.index))
    market = universe.build(subfunds, returns, cfg["rebalance"])

    forecasts = pd.read_parquet(archive / "forecasts.parquet")
    forecasts = forecasts.loc[(forecasts.variant == "base") & forecasts.loss.notna()]
    if args.sample != "all":
        forecasts = forecasts.loc[forecasts["sample"] == args.sample]
    if args.dates:
        missing = set(args.dates).difference(forecasts.date)
        if missing:
            parser.error(f"Brak rozliczonych prognoz dla dat {sorted(missing)}")
        forecasts = forecasts.loc[forecasts.date.isin(args.dates)]
    if forecasts.empty:
        parser.error("Brak rozliczonych prognoz dla wybranej próby")
    selected = forecasts.date.unique()
    tickers = pd.read_parquet(archive / "weights_tickers.parquet")
    tickers = tickers.loc[tickers.date.isin(selected)].assign(variant="base")
    fund = pd.read_parquet(archive / "weights_W.parquet")
    fund = fund.loc[(fund.variant == "base") & fund.date.isin(selected)]
    by_ticker = dict(tuple(tickers.groupby("date")))
    by_fund = dict(tuple(fund.groupby("date")))

    tasks = {t: (t, g, by_ticker[t], by_fund[t], positions.get(t, {}),
                 options["kappa"], market, local, cfg, bcfg, allocation) for t, g in forecasts.groupby("date")}
    done = {}
    if args.checkpoint:
        args.checkpoint.mkdir(parents=True, exist_ok=True)
        done = {t: pd.read_parquet(path) for t in tasks
                if (path := args.checkpoint / f"{t.date()}.parquet").exists()}
        tasks = {t: task for t, task in tasks.items() if t not in done}

    def save(t, result):
        done[t] = result
        if args.checkpoint:
            write_parquet(result, args.checkpoint / f"{t.date()}.parquet")
        print(f"{len(done)}/{len(selected)} {t.date()}", flush=True)

    if args.jobs <= 1:
        for t, task in tasks.items():
            save(t, compare(*task))
    else:
        with ProcessPoolExecutor(max_workers=args.jobs, mp_context=mp.get_context("spawn")) as executor:
            futures = {executor.submit(compare, *task): t for t, task in tasks.items()}
            for future in as_completed(futures):
                save(futures[future], future.result())
    rows = [done[t] for t in sorted(done)]

    out = pd.concat(rows, ignore_index=True)
    alpha = float(cfg["rebalance"]["es_alpha"])
    summary_rows = []
    for sample, g in out.groupby("sample"):
        groups = {"all": g, "models": g[g.model != "-"], "options": g[g.strategy.str.endswith("_ov")],
                  "min_es_ov": g[g.strategy == "min_es_ov"]}
        for group, part in groups.items():
            if part.empty:
                continue
            comparable_es = part[["es_old", "es_blocks1", "es_regime"]].gt(0).all(axis=1)
            for method in ("old", "blocks1", "regime"):
                flag = part[f"hit_{method}"].astype(bool)
                excess = part.loss - part[f"var_{method}"]
                quantile_score = alpha * excess.clip(lower=0) - (1 - alpha) * excess.clip(upper=0)
                shared = part.loc[comparable_es]
                q, e = shared[f"var_{method}"], shared[f"es_{method}"]
                fz0 = (shared[f"hit_{method}"].astype(bool) * (shared.loss - q) / ((1 - alpha) * e)
                       + q / e + np.log(e) - 1)
                summary_rows.append({
                    "sample": sample, "group": group, "forecast": method,
                    "months": part.date.nunique(), "forecasts": len(part),
                    "hits": int(flag.sum()), "expected_hits": len(part) * (1 - alpha),
                    "rate_percent": 100 * flag.mean(),
                    "kupiec_pass_percent": kupiec_pass_percent(part, method, alpha),
                    "mean_quantile_score": quantile_score.mean(),
                    "mean_fz0_positive_es": fz0.mean(),
                    "fz0_forecasts": len(shared),
                    "hits_with_profit": int((flag & part.loss.lt(0)).sum()),
                    "hits_with_loss": int((flag & part.loss.gt(0)).sum()),
                    "hits_at_zero_return": int((flag & part.loss.eq(0)).sum()),
                })
    summary = pd.DataFrame(summary_rows)
    args.output.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output / "forecasts.csv", index=False, sep=";", decimal=",")
    summary.to_csv(args.output / "summary.csv", index=False, sep=";", decimal=",")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
