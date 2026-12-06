"""Estymacja modelu (marginesy + R-vine) w oknie danych i scenariusze stóp zwrotu w horyzoncie H.

Scenariusz s: kopuła R-vine generuje H dziennych wektorów U ∈ (0,1)^N (innowacje iid
w czasie), kwantyle skew-t dają innowacje z, a rekursja AR(1)–GJR-GARCH(1,1) – ścieżkę
log-stóp startującą ze stanu warunkowego na koniec okna. Wynik: proste stopy zwrotu
aktywów w horyzoncie R_i = exp(Σ_h r_ih) − 1 (PLN).

Adaptacyjna liczba scenariuszy (``simulate_adaptive``): partie po B scenariuszy; po każdej partii
(od N ≥ n_min) dla portfeli kontrolnych k (równe wagi w każdym sub-funduszu oraz równe wagi
sub-funduszy) liczone są straty L = −Rᵀw, VaR̂_α, ÊS_α i błąd standardowy

    SE(ÊS_α) = √( [Var(L | L > VaR_α) + α (ES_α − VaR_α)²] / ((1 − α) N) ),

a symulacja kończy się, gdy max_k SE_k / |ÊS_k| ≤ ε albo N ≥ n_max.

Wspólne liczby losowe: wejściowe W ~ U(0, 1) kolejnych partii pochodzą ze strumienia zależnego
tylko od daty, więc modele przyjmujące W (vine, Gauss, niezależność) dzielą te same W, a pierwsze
N scenariuszy są identyczne niezależnie od liczby partii. Losowość specyficzna dla modelu
(χ² kopuły t, kopuła empiryczna) pochodzi ze strumienia zależnego od daty i identyfikatora modelu.
Dla opóźnienia wykonania L symulowanych jest H + L dni, a suma obejmuje dni L+1, …, L+H.
Warianty z innym opóźnieniem L' (``extra_skips``, np. L' = 0 w analizie wrażliwości) korzystają z tych
samych ścieżek dziennych (H + max L dni): R(L') = exp(Σ_{h=L'+1}^{L'+H} r_h) − 1.

Aktywa deterministyczne (``MarginFit.deterministic``, SF10) nie należą do modelu zależności: kopuła generuje
U tylko dla aktywów stochastycznych (``dep_model.names``), a stopa aktywa deterministycznego w scenariuszu
to R_i = exp(H·μ̂_i) − 1 we wszystkich scenariuszach.
"""

from __future__ import annotations

import logging
import time
import zlib
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from pf.backtest.data import eligible_assets  # noqa: F401 (ponowny eksport)
from pf.models.margins import MarginFit, fit_margins, residual_panel, simulate_daily, simulate_paths
from pf.models.rvine import RVine, pseudo_observations
from pf.opt.cvar import empirical_es

log = logging.getLogger(__name__)


@dataclass
class Model:
    assets: list[str]
    margins: dict[str, MarginFit]
    vine: RVine                       # na aktywach stochastycznych (``vine.names``)
    panel_obs: int
    end_date: pd.Timestamp


def full_uniforms(U_stoch: np.ndarray, margins: list[MarginFit], names=None) -> np.ndarray:
    """U (S, H, d) dla wszystkich aktywów z U kopuły (S, H, d_s) dla aktywów stochastycznych (kolejność
    ``margins``); kolumny aktywów deterministycznych = 1/2 (ignorowane w ``simulate_daily``)."""
    stoch = [j for j, m in enumerate(margins) if not m.deterministic]
    if len(stoch) == len(margins):
        return U_stoch
    if names is not None and list(names) != [margins[j].name for j in stoch]:
        raise ValueError("Kolejność aktywów modelu zależności różni się od marginesów stochastycznych")
    S, H = U_stoch.shape[:2]
    U = np.full((S, H, len(margins)), 0.5)
    U[:, :, stoch] = U_stoch
    return U


def estimate(window: pd.DataFrame, models_cfg: dict, min_obs: int, jobs: int | None = None,
             deterministic=()) -> Model:
    """Marginesy i R-vine na log-stopach z ``window`` (daty × tickery); ``deterministic`` – aktywa SF10."""
    rcfg = models_cfg.get("rebalance", {})
    assets = eligible_assets(window, min_obs, deterministic, rcfg.get("min_obs_deterministic"))
    excluded = sorted(set(window.columns) - set(assets))
    if excluded:
        log.info("Pominięte (mniej niż %d obserwacji): %s", min_obs, ", ".join(excluded))
    mcfg, vcfg = models_cfg["margins"], models_cfg["rvine"]
    det = [a for a in assets if a in set(deterministic)]
    fits, z = fit_margins(window[assets], scale=mcfg["scale"], jobs=jobs, deterministic=det,
                          n_last=mcfg.get("deterministic_sessions", 21))
    panel = residual_panel(z)
    U = pseudo_observations(panel.to_numpy())
    vine = RVine.fit(U, list(panel.columns), truncation=vcfg["truncation"], families=tuple(vcfg["families"]),
                     rotations=vcfg["rotations"], criterion=vcfg["criterion"],
                     indep_level=vcfg["indep_test_level"], t_df_bounds=tuple(vcfg["t_df_bounds"]),
                     estimation=vcfg.get("estimation", "itau"))
    return Model(assets, fits, vine, len(panel), window.index.max())


def simulate(model: Model, n_scenarios: int, horizon: int, rng: np.random.Generator) -> pd.DataFrame:
    """Proste stopy zwrotu aktywów w horyzoncie (n_scenarios × N)."""
    margins = [model.margins[a] for a in model.assets]
    U = model.vine.simulate(n_scenarios * horizon, rng).reshape(n_scenarios, horizon, model.vine.d)
    U = full_uniforms(U, margins, model.vine.names)
    logret = simulate_paths(margins, U, eps_cap=None)  # wyniki historyczne
    return pd.DataFrame(np.expm1(logret), columns=model.assets)


def load_model(vine_path, margins_path, end_date: pd.Timestamp, panel_obs: int) -> Model:
    """Odtworzenie modelu zapisanego przez pipeline rebalansowania (R-vine + parametry GARCH)."""
    vine = RVine.load(vine_path)
    rows = pd.read_parquet(margins_path).to_dict(orient="records")
    margins = {r["name"]: MarginFit(**r) for r in rows}
    return Model(list(margins), margins, vine, int(panel_obs), pd.Timestamp(end_date))


# --------------------------------------------------------------------------- scenariusze adaptacyjne

def es_with_se(losses: np.ndarray, alpha: float) -> tuple[float, float, float]:
    """(VaR̂_α, ÊS_α, SE(ÊS_α)) z próby strat; SE ze wzoru asymptotycznego (ogon: straty > VaR̂)."""
    x = np.sort(np.asarray(losses, dtype=float))[::-1]
    n = len(x)
    k = (1.0 - alpha) * n
    m = max(int(np.floor(k)), 1)
    var = float(x[min(m, n - 1)]) if m < n else float(x[-1])
    es = empirical_es(x, alpha)
    tail = x[:m]
    v_tail = float(tail.var(ddof=1)) if m > 1 else 0.0
    se = float(np.sqrt((v_tail + alpha * (es - var) ** 2) / ((1.0 - alpha) * n)))
    return var, es, se


def model_seed(seed: int, t: pd.Timestamp, model: str | None = None) -> list[int]:
    """Ziarno RNG z daty (i identyfikatora modelu – stabilny CRC32 nazwy)."""
    base = [int(seed), int(pd.Timestamp(t).strftime("%Y%m%d"))]
    return base if model is None else base + [zlib.crc32(model.encode("utf-8"))]


def control_portfolios(assets: list[str], subfunds: dict[str, dict]) -> dict[str, np.ndarray]:
    """Portfele kontrolne: równe wagi w każdym sub-funduszu oraz równe wagi sub-funduszy (\"EW\")."""
    pos = {a: i for i, a in enumerate(assets)}
    out = {}
    for sf, spec in subfunds.items():
        members = [pos[a] for a in spec["tickers"] if a in pos]
        if members:
            w = np.zeros(len(assets))
            w[members] = 1.0 / len(members)
            out[sf] = w
    if out:
        out["EW"] = np.mean(list(out.values()), axis=0)
    return out


@dataclass
class ScenarioSet:
    R: np.ndarray                      # proste stopy zwrotu aktywów w horyzoncie (N × d)
    assets: list[str]
    stats: pd.DataFrame                # portfel, VaR, ES, SE, SE/|ES|
    n_batches: int
    converged: bool
    seconds: float
    rel_se_target: float
    meta: dict = field(default_factory=dict)
    R_alt: dict = field(default_factory=dict)  # opóźnienie L' → scenariusze (N × d) z tych samych ścieżek

    def for_lag(self, lag: int) -> np.ndarray:
        return self.R if lag == self.meta.get("skip", lag) else self.R_alt[lag]

    @property
    def n(self) -> int:
        return len(self.R)


def portfolio_stats(R: np.ndarray, portfolios: dict[str, np.ndarray], alpha: float) -> pd.DataFrame:
    rows = []
    for name, w in portfolios.items():
        var, es, se = es_with_se(-R @ w, alpha)
        rows.append({"portfolio": name, "var": var, "es": es, "se": se,
                     "rel_se": se / abs(es) if es != 0 else np.inf})
    return pd.DataFrame(rows)


def trailing_market_volatility(returns: pd.DataFrame) -> np.ndarray:
    """Zmienność 21-sesyjna średniej stopy instrumentów z panelu dziennego."""
    return returns.drop(columns="USDPLN", errors="ignore").mean(axis=1).rolling(21).std().to_numpy()


def conditional_block_sampler(U: np.ndarray, market_shocks: np.ndarray, block_days: int,
                              stress_quantile: float, *, volatility: np.ndarray | None = None):
    """Losuj pierwszy blok po sesji z takim samym stanem stresu jak ostatnia sesja okna."""
    if block_days < 2 or not 0 < stress_quantile < 1:
        raise ValueError("Bootstrap wymaga bloku >= 2 sesji i kwantyla z przedziału (0, 1).")
    starts = np.arange(1, len(U) - block_days + 1)
    if not len(starts):
        raise ValueError("Za mało obserwacji na pełny blok i poprzedzającą go sesję.")
    threshold = np.quantile(market_shocks, stress_quantile)
    stressed = market_shocks <= threshold
    first_starts = starts[stressed[starts - 1] == stressed[-1]]
    if not len(first_starts):
        first_starts = starts
    high_starts = np.empty(0, dtype=int)
    if volatility is not None and np.isfinite(volatility[-1]):
        high_threshold = np.nanquantile(volatility, 0.80)
        if volatility[-1] >= high_threshold:
            high_starts = starts[volatility[starts - 1] >= high_threshold]
    offsets = np.arange(block_days)

    def sample(n: int, horizon: int, rng: np.random.Generator) -> np.ndarray:
        n_blocks = (horizon + block_days - 1) // block_days
        indices = rng.choice(starts, size=(n, n_blocks))
        indices[:, 0] = rng.choice(first_starts, size=n)
        if len(high_starts) and n_blocks > 1:
            shape = (n, n_blocks - 1)
            use_high = rng.random(shape) < 0.5
            high_indices = rng.choice(high_starts, size=shape)
            indices[:, 1:] = np.where(use_high, high_indices, indices[:, 1:])
        rows = (indices[:, :, None] + offsets).reshape(n, -1)[:, :horizon]
        return U[rows]

    return sample


def simulate_adaptive(margins: list[MarginFit], dep_model, horizon: int, portfolios: dict[str, np.ndarray],
                      scfg: dict, alpha: float, w_rng: np.random.Generator, model_rng: np.random.Generator,
                      skip: int = 0, rel_se: float | None = None, extra_skips: tuple[int, ...] = (),
                      eps_cap: float | None = 2.0, block_sampler=None) -> ScenarioSet:
    """Scenariusze w partiach do osiągnięcia max_k SE/|ES| ≤ ε (lub n_max); ``dep_model`` – DependenceModel."""
    t0 = time.time()
    eps = float(rel_se if rel_se is not None else scfg["rel_se"])
    B, n_min, n_max = int(scfg["batch"]), int(scfg["n_min"]), int(scfg["n_max"])
    extra = tuple(sorted(set(extra_skips) - {skip}))
    H = horizon + max((skip,) + extra)
    d_s = sum(not m.deterministic for m in margins)          # wymiar kopuły (aktywa stochastyczne)
    blocks, alt_blocks, N, n_batches = [], {k: [] for k in extra}, 0, 0
    stats, converged = None, False
    while N < n_max:
        b = min(B, n_max - N)
        W = w_rng.random((b * H, d_s))
        if block_sampler is None:
            U = dep_model.simulate(b * H, model_rng, W=W).reshape(b, H, d_s)
        else:
            U = block_sampler(b, H, model_rng)
        U = full_uniforms(U, margins, getattr(dep_model, "names", None))
        daily = simulate_daily(margins, U, eps_cap, discrete_uniforms=block_sampler is not None)
        blocks.append(np.expm1(daily[:, skip:skip + horizon, :].sum(axis=1)))
        for k in extra:
            alt_blocks[k].append(np.expm1(daily[:, k:k + horizon, :].sum(axis=1)))
        N += b
        n_batches += 1
        if N >= n_min:
            stats = portfolio_stats(np.vstack(blocks), portfolios, alpha)
            if stats["rel_se"].max() <= eps:
                converged = True
                break
    R = np.vstack(blocks)
    if stats is None:
        stats = portfolio_stats(R, portfolios, alpha)
    return ScenarioSet(R, [m.name for m in margins], stats, n_batches, converged, time.time() - t0, eps,
                       meta={"skip": skip}, R_alt={k: np.vstack(v) for k, v in alt_blocks.items()})
