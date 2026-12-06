"""Rozkłady brzegowe: AR(1)–GJR-GARCH(1,1) z rozkładem skośnym t Hansena (pakiet ``arch``).

    r_t = μ + φ r_{t−1} + ε_t,   ε_t = σ_t z_t,   z_t ~ skew-t(η, λ),
    σ_t² = ω + (α + γ·1[ε_{t−1} < 0]) ε_{t−1}² + β σ_{t−1}².

Estymacja na stopach ×``scale`` (stabilność numeryczna) na dniach sesyjnych danego aktywa.
Do estymacji kopuły służą standaryzowane reszty ẑ_t (pseudo-obserwacje z rang – podejście
półparametryczne), do symulacji – kwantyle dopasowanego rozkładu skew-t.

Prognoza poza próbą (``MarginFit.pit_forward``): dla nowych sesji t = T+1, T+2, … filtr GARCH
z parametrami z okna, start ze stanu (r_T, ε_T, σ_T²):
    σ_t² = ω + (α + γ·1[ε_{t−1} < 0]) ε_{t−1}² + β σ_{t−1}²,   ε_t = r_t − μ − φ r_{t−1},
    u_t = F_skewt(ε_t / σ_t; η, λ)  (PIT, przy poprawnym modelu u_t ~ U(0, 1) iid).
Sesje bez notowania danego aktywa (NaN) są pomijane: u_t = NaN, stan filtra bez zmian.

Panel reszt łączy GPW i giełdy USA: zaczyna się od dnia, w którym notowane są już wszystkie aktywa
(okresy przed debiutem nie są wypełniane), dni, w których cały rynek był zamknięty (święta), są
usuwane, a pojedyncze braki (dni bez obrotu danego instrumentu) wypełniane są ẑ = 0.
Zamknięcie GPW (17:00), NYSE (22:00 czasu polskiego) i fixing NBP (ok. 11:50) nie są synchroniczne, co
zniekształca dzienną zależność między rynkami i między ceną w USD a kursem. Dlatego kopuły można szacować
na sumach reszt z k kolejnych sesji (``residual_panel(agg_days=k)``, ``dependence.aggregation``).

Margines deterministyczny (``kind = "deterministic"``, obligacje oszczędnościowe SF10): stopa aktywa
w horyzoncie jest znana ex ante (oprocentowanie bieżącego okresu odsetkowego), więc rozkład brzegowy
jest zdegenerowany (punktowy). Prognoza dziennej log-stopy to średnia z ostatnich ``n_last`` sesji okna,
    μ̂ = (1/n) Σ_{t=T−n+1}^{T} r_t,   r_h = μ̂ dla h = 1, …, H,
bez innowacji (σ = 0). Dla rozkładu niecągłego kopuła nie jest jednoznaczna (tw. Sklara), a aktywo
o stopie stałej w scenariuszach jest niezależne od pozostałych – aktywa deterministyczne nie wchodzą
do panelu reszt ani do modeli zależności.
"""

from __future__ import annotations

import logging
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


@dataclass
class MarginFit:
    name: str
    mu: float
    phi: float
    omega: float
    alpha: float
    gamma: float
    beta: float
    eta: float
    lam: float
    scale: float
    last_r: float        # ostatnia stopa (×scale)
    last_eps: float      # ostatnia innowacja ε_T (×scale)
    last_sigma2: float   # σ_T² (×scale²)
    loglik: float
    n_obs: int
    converged: bool
    eps_absmax: float = float("nan")   # max_t |ε̂_t| w oknie (×scale) – winsoryzacja innowacji w symulacji
    kind: str = "garch"                # "garch" | "deterministic" (stopa znana ex ante, σ = 0)

    @property
    def deterministic(self) -> bool:
        return self.kind == "deterministic"

    def next_sigma2(self) -> float:
        lev = self.gamma if self.last_eps < 0 else 0.0
        return self.omega + (self.alpha + lev) * self.last_eps ** 2 + self.beta * self.last_sigma2

    def standardized_forward(self, r_new) -> np.ndarray:
        """ε_t / σ_t dla nowych sesji (filtr GARCH naprzód od stanu na koniec okna; NaN – brak sesji)."""
        y = self.scale * np.asarray(r_new, dtype=float)
        z = np.full(len(y), np.nan)
        if self.deterministic:
            return z
        r_prev, eps_prev, s2_prev = self.last_r, self.last_eps, self.last_sigma2
        for t, yt in enumerate(y):
            if not np.isfinite(yt):
                continue
            s2 = self.omega + (self.alpha + (self.gamma if eps_prev < 0 else 0.0)) * eps_prev ** 2 \
                + self.beta * s2_prev
            eps = yt - self.mu - self.phi * r_prev
            z[t] = eps / np.sqrt(s2)
            r_prev, eps_prev, s2_prev = yt, eps, s2
        return z

    def pit_forward(self, r_new) -> np.ndarray:
        """u_t = F_skewt((r_t − μ − φ r_{t−1}) / σ_t) dla sesji po oknie estymacji (r_new w jednostkach pierwotnych)."""
        z = self.standardized_forward(r_new)
        u = np.full(len(z), np.nan)
        ok = np.isfinite(z)
        if ok.any():
            u[ok] = skewt_cdf(z[ok], self.eta, self.lam)
        return u

    def to_dict(self) -> dict:
        return asdict(self)


def fit_margin(r: pd.Series, scale: float = 100.0) -> tuple[MarginFit, pd.Series]:
    """Dopasowanie modelu do szeregu log-stóp (bez braków); zwraca parametry i reszty ẑ_t."""
    from arch import arch_model

    y = scale * r.dropna()
    model = arch_model(y, mean="AR", lags=1, vol="GARCH", p=1, o=1, q=1, dist="skewt", rescale=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = model.fit(disp="off", show_warning=False)
    p = res.params
    phi_name = [k for k in p.index if k.endswith("[1]") and k not in ("alpha[1]", "gamma[1]", "beta[1]")][0]
    z = res.std_resid.dropna()
    fit = MarginFit(
        name=str(r.name), mu=float(p["Const"]), phi=float(p[phi_name]), omega=float(p["omega"]),
        alpha=float(p["alpha[1]"]), gamma=float(p["gamma[1]"]), beta=float(p["beta[1]"]),
        eta=float(p["eta"]), lam=float(p["lambda"]), scale=scale, last_r=float(y.iloc[-1]),
        last_eps=float(res.resid.iloc[-1]), last_sigma2=float(res.conditional_volatility.iloc[-1] ** 2),
        loglik=float(res.loglikelihood), n_obs=int(len(y)), converged=bool(res.convergence_flag == 0),
        eps_absmax=float(np.nanmax(np.abs(res.resid))),
    )
    return fit, z.rename(r.name)


DETERMINISTIC_SESSIONS = 21   # n w prognozie μ̂ marginesu deterministycznego


def fit_deterministic(r: pd.Series, scale: float = 100.0, n_last: int = DETERMINISTIC_SESSIONS) -> MarginFit:
    """Margines deterministyczny: r_h = μ̂ (średnia ostatnich ``n_last`` sesji), σ = 0."""
    y = scale * r.dropna()
    mu = float(y.iloc[-n_last:].mean()) if len(y) else 0.0
    return MarginFit(name=str(r.name), mu=mu, phi=0.0, omega=0.0, alpha=0.0, gamma=0.0, beta=0.0,
                     eta=float("nan"), lam=float("nan"), scale=scale, last_r=mu, last_eps=0.0, last_sigma2=0.0,
                     loglik=float("nan"), n_obs=int(len(y)), converged=True, eps_absmax=0.0, kind="deterministic")


def _fit_one(args):
    r, scale = args
    return fit_margin(r, scale)


def fit_margins(returns: pd.DataFrame, scale: float = 100.0, jobs: int | None = None, deterministic=(),
                n_last: int = DETERMINISTIC_SESSIONS) -> tuple[dict[str, MarginFit], pd.DataFrame]:
    """Dopasowanie marginesów dla wszystkich kolumn; zwraca parametry i panel reszt ẑ.

    Kolumny z ``deterministic`` dostają margines deterministyczny (``fit_deterministic``) i nie wchodzą
    do panelu reszt (kolumny panelu: pozostałe aktywa w kolejności ``returns``)."""
    det = set(deterministic)
    stoch = [c for c in returns.columns if c not in det]
    tasks = [(returns[c], scale) for c in stoch]
    if jobs == 1 or len(tasks) <= 1:
        out = [_fit_one(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=jobs) as ex:
            out = list(ex.map(_fit_one, tasks))
    fitted = {f.name: f for f, _ in out}
    fitted.update({c: fit_deterministic(returns[c], scale, n_last) for c in returns.columns if c in det})
    fits = {str(c): fitted[str(c)] for c in returns.columns}
    bad = [n for n, f in fits.items() if not f.converged]
    if bad:
        log.warning("Brak zbieżności estymacji GARCH: %s", ", ".join(bad))
    z = (pd.concat([z for _, z in out], axis=1) if out else pd.DataFrame(index=returns.index)).reindex(columns=stoch)
    return fits, z


FX_ASSETS = ("USDPLN",)   # kursy walut (kurs średni NBP – kalendarz GPW), aktywa modelu spoza sub-funduszy


def default_market(ticker: str) -> str:
    """Rynek aktywa w panelu reszt: GPW (``.WA``) i kurs NBP – 'PL', pozostałe – 'US'."""
    return "PL" if str(ticker).endswith(".WA") or ticker in FX_ASSETS else "US"


def aggregation_spec(dcfg: dict | None) -> tuple[int, bool]:
    """(k, overlap) z ``dependence.aggregation`` (``config/models.yaml``); brak sekcji → (1, True) – panel dzienny."""
    a = (dcfg or {}).get("aggregation") or {}
    return max(int(a.get("days", 1)), 1), bool(a.get("overlap", True))


def residual_panel(z: pd.DataFrame, market_of=default_market, trim_leading: bool = True, agg_days: int = 1,
                   overlap: bool = True) -> pd.DataFrame:
    """Usuwa dni zamknięcia całego rynku, pozostałe braki zastępuje ẑ = 0.

    ``trim_leading``: panel zaczyna się w dniu, od którego notowane są wszystkie aktywa (max pierwszych
    obserwacji). Okresy przed debiutem instrumentu nie są „pojedynczymi brakami” – wypełnienie ich ẑ = 0
    tworzy długie serie wiązań, zaniża zależność i czyni macierz sin(πτ̂/2) nieokreśloną.

    ``agg_days`` = k > 1: panel sum reszt z k kolejnych sesji kalendarza łącznego,

        s_t = Σ_{j=0}^{k−1} ẑ_{t−j}   (brak notowania → 0),

    nakładających się (``overlap``, krok 1 sesja) albo rozłącznych (bloki liczone od końca okna). Zamknięcia
    GPW i NYSE oraz fixing NBP nie są synchroniczne, więc część zależności dziennej ujawnia się z opóźnieniem
    jednej sesji: cov(Σ_k ẑ_i, Σ_k ẑ_j) = k·γ_ij(0) + (k−1)·(γ_ij(1) + γ_ji(1)) dla zależności ograniczonej do
    opóźnienia 1. Kopuła szacowana na sumach k-dniowych odtwarza więc zależność w horyzoncie wielodniowym
    (dla k → ∞ długookresową), a nie tylko jednoczesną. Wiersz pozostaje w panelu, jeśli każdy rynek miał w nim
    co najmniej jedną sesję (dla k = 1: reguła dni zamknięcia całego rynku).
    """
    if trim_leading and len(z.columns):
        first = z.apply(pd.Series.first_valid_index).dropna()
        if len(first):
            z = z.loc[z.index >= first.max()]
    k = max(int(agg_days), 1)
    markets = pd.Series({c: market_of(c) for c in z.columns})
    open_all = np.ones(len(z), dtype=bool)
    for m in markets.unique():
        is_open = z[markets.index[markets == m]].notna().any(axis=1)
        if k > 1:
            is_open = is_open.astype(float).rolling(k).sum() > 0
        open_all &= is_open.to_numpy()
    if k == 1:
        return z[open_all].fillna(0.0)
    sums = z.fillna(0.0).rolling(k).sum()
    keep = open_all.copy()
    keep[: k - 1] = False                                  # niepełne sumy na początku okna
    if not overlap:
        block = np.zeros(len(z), dtype=bool)
        block[len(z) - 1::-k] = True                       # bloki rozłączne liczone od ostatniej sesji
        keep &= block
    return sums[keep]


def skewt_ppf(u: np.ndarray, eta: float, lam: float) -> np.ndarray:
    from arch.univariate import SkewStudent

    return SkewStudent().ppf(np.asarray(u, dtype=float), np.array([eta, lam]))


def skewt_cdf(z: np.ndarray, eta: float, lam: float) -> np.ndarray:
    from arch.univariate import SkewStudent

    return SkewStudent().cdf(np.asarray(z, dtype=float), np.array([eta, lam]))


SIM_EPS_CAP = 2.0   # domyślne k w |ε| ≤ k·max_t|ε̂_t| (config/models.yaml: margins.sim_eps_cap)


def simulate_daily(fits: list[MarginFit], U: np.ndarray, eps_cap: float | None = SIM_EPS_CAP,
                   *, discrete_uniforms: bool = False) -> np.ndarray:
    """Dzienne log-stopy (S, H, d) w jednostkach pierwotnych dla wartości kopuły ``U`` (S, H, d).

    Innowacje z_h = F_skewt⁻¹(U_h), rekursja AR(1)–GJR-GARCH(1,1) startująca ze stanu na koniec próby.
    Winsoryzacja: ε_h = clip(σ_h z_h, ±k·max_t|ε̂_t|) (``eps_cap`` = k; None – bez ograniczenia). Przy rozkładzie
    skośnym t z η < 4 (nieskończona kurtoza) i silnym efekcie ARCH skrajne kwantyle (u → 1 − 10⁻¹²) uruchamiają
    eksplozję rekursji σ² w symulacji (np. LPP.WA, okno do 2013-10: η = 2,79, α + γ = 0,33 → miesięczna stopa
    rzędu 10¹⁹); ograniczenie do k-krotności największej innowacji z 5 lat okna zachowuje grube ogony, ale
    wyklucza ścieżki bez sensu ekonomicznego.
    Aktywa deterministyczne (``MarginFit.deterministic``): r_h = μ̂ niezależnie od U (kolumna U ignorowana).
    """
    S, H, d = U.shape
    assert d == len(fits)
    par = {k: np.array([getattr(f, k) for f in fits]) for k in
           ("mu", "phi", "omega", "alpha", "gamma", "beta", "scale", "last_r")}
    Z = np.zeros_like(U)
    for j, f in enumerate(fits):
        if not f.deterministic:
            u = U[:, :, j].ravel()
            if discrete_uniforms:
                ranks, inverse = np.unique(u, return_inverse=True)
                z = skewt_ppf(ranks, f.eta, f.lam)[inverse]
            else:
                z = skewt_ppf(u, f.eta, f.lam)
            Z[:, :, j] = z.reshape(S, H)
    sigma2 = np.tile(np.array([f.next_sigma2() for f in fits]), (S, 1))
    r_prev = np.tile(par["last_r"], (S, 1))
    cap = None
    if eps_cap is not None:
        cap = np.array([eps_cap * f.eps_absmax if np.isfinite(f.eps_absmax) else np.inf for f in fits])
    out = np.empty((S, H, d))
    for h in range(H):
        eps = np.sqrt(sigma2) * Z[:, h, :]
        if cap is not None:
            eps = np.clip(eps, -cap, cap)
        r = par["mu"] + par["phi"] * r_prev + eps
        out[:, h, :] = r
        sigma2 = par["omega"] + (par["alpha"] + par["gamma"] * (eps < 0)) * eps ** 2 + par["beta"] * sigma2
        r_prev = r
    return out / par["scale"]


def simulate_paths(fits: list[MarginFit], U: np.ndarray, skip: int = 0, eps_cap: float | None = SIM_EPS_CAP
                   ) -> np.ndarray:
    """Skumulowane log-stopy w horyzoncie dla scenariuszy z kopuły.

    ``U`` – tablica (S, H, d) wartości kopuły dla kolejnych dni; zwraca (S, d) sumy log-stóp z dni
    h = skip, …, H − 1 (w jednostkach pierwotnych, tj. /scale), startując ze stanu GARCH na koniec próby.
    ``skip`` = opóźnienie wykonania: dni między końcem okna a otwarciem pozycji nie wchodzą do sumy,
    ale przesuwają stan GARCH.
    """
    return simulate_daily(fits, U, eps_cap)[:, skip:, :].sum(axis=1)
