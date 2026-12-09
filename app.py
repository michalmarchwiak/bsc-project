"""Laboratorium portfela. Ankieta edukacyjna i wyniki badania projektu."""

from collections.abc import Iterable, Mapping
from datetime import date

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from pf import ROOT, config, universe
from pf.backtest import engine, metrics
from pf.backtest.data import covered_subfunds
from pf.portfolio import deterministic_tickers, load_subfunds, lookthrough_matrix, subfund_returns
from pf.sim.scenarios import es_with_se, trailing_market_volatility
from pipelines.backtest import all_dates, prepare_returns


EXAMPLE_CAPITAL = 10_000
RISK_ANSWERS = {
    "low": "Chcę możliwie małych wahań",
    "medium": "Akceptuję niewielkie spadki",
    "elevated": "Akceptuję umiarkowane spadki",
    "high": "Akceptuję duże wahania i spadki",
}
HORIZONS = {
    "short": ("Do 12 miesięcy", "low"),
    "medium": ("Powyżej roku do 3 lat", "elevated"),
    "long": ("Ponad 3 lata", "high"),
}


# Szablon edukacyjny. Profile badawcze służą wyłącznie jako odniesienie w backteście.
PROFILE_LEVELS = {
    "low": {"label": "Niska tolerancja", "target_fraction": 0.15, "research_profile": "P1"},
    "medium": {"label": "Umiarkowana tolerancja", "target_fraction": 0.35, "research_profile": "P2"},
    "elevated": {"label": "Podwyższona tolerancja", "target_fraction": 0.60, "research_profile": "P4"},
    "high": {"label": "Wysoka tolerancja", "target_fraction": 0.85, "research_profile": "P5"},
}

PREFERENCE_ASSETS = {
    "equity": "Akcje szerokiego rynku",
    "sovereign_bonds": "Obligacje skarbowe",
    "corporate_ig": "Obligacje firm z wyższą oceną kredytową",
    "high_yield": "Obligacje firm o podwyższonym ryzyku",
    "gold_miners": "Złoto i akcje spółek wydobywczych",
    "reit": "Spółki nieruchomości (REIT)",
}

PREFERENCE_MARKETS = {
    "poland": "Polska · akcje i obligacje skarbowe",
    "usa": "USA · akcje i obligacje skarbowe",
    "developed_ex_us": "Rynki rozwinięte poza USA",
    "emerging": "Rynki wschodzące",
    "cross_market": "Pozostałe subfundusze · obligacje firm, złoto i REIT",
}

# Przypisanie dotyczy koszyków w projekcie. SF8 obejmuje razem złoto i spółki
# wydobywcze. Ostatnia grupa rynków obejmuje koszyki kredytowe, złoto i REIT.
PROFILE_FUND_TAGS = {
    "SF1": ("equity", "poland"),
    "SF2": ("equity", "usa"),
    "SF3": ("equity", "developed_ex_us"),
    "SF4": ("equity", "emerging"),
    "SF5": ("sovereign_bonds", "usa"),
    "SF6": ("corporate_ig", "cross_market"),
    "SF7": ("high_yield", "cross_market"),
    "SF8": ("gold_miners", "cross_market"),
    "SF9": ("reit", "cross_market"),
    "SF10": ("sovereign_bonds", "poland"),
}

PROFILE_BOND_SHARES = {"SF10": 3, "SF5": 2, "SF6": 1}


RESEARCH_RUN_ID = "7d0ff370e76f"
RESEARCH_SAMPLES = {
    "holdout": "Okres testowy · 2021–2026",
    "calibration": "Okres kalibracji · 2008–2020",
}
RESEARCH_METHODS = {
    "old": "Pierwotna metoda",
    "blocks1": "Bloki historyczne",
    "regime": "Bloki i zmienność",
}
RESEARCH_MODELS = {
    "rvine": "R-vine", "cvine": "C-vine", "dvine": "D-vine", "gauss": "Gauss",
    "student_t": "t-Studenta", "indep": "Niezależność", "empirical": "Empiryczny",
}


def eligible_profile_funds(available, *, asset_types=None, markets=None):
    """Zwróć dostępne koszyki spełniające oba filtry. None oznacza wszystkie opcje."""
    available = set(available)
    asset_types = set(PREFERENCE_ASSETS if asset_types is None else asset_types)
    markets = set(PREFERENCE_MARKETS if markets is None else markets)
    return tuple(
        code
        for code, (asset_type, market) in PROFILE_FUND_TAGS.items()
        if code in available and asset_type in asset_types and market in markets
    )


def _allocate_profile_group(codes, shares, basis_points):
    """Podziel pulę w punktach bazowych. Dzięki temu wagi z dwoma miejscami sumują się do 100%."""
    if not codes:
        return {}
    denominator = sum(shares.get(code, 1) for code in codes)
    parts = [divmod(basis_points * shares.get(code, 1), denominator) for code in codes]
    leftover = basis_points - sum(weight for weight, _ in parts)
    order = sorted(range(len(parts)), key=lambda index: -parts[index][1])
    extra = set(order[:leftover])
    return {
        code: (weight + (index in extra)) / 10_000
        for index, (code, (weight, _)) in enumerate(zip(codes, parts))
    }


def profile_allocation(level, eligible):
    """Zwróć wagi w ułamkach i krótkie uzasadnienie użytej reguły."""
    if level not in PROFILE_LEVELS:
        raise ValueError("Wybierz jeden z dostępnych poziomów tolerancji ryzyka.")
    eligible = set(eligible)
    if not eligible or not eligible.issubset(PROFILE_FUND_TAGS):
        raise ValueError("Żaden subfundusz nie spełnia obu filtrów. Zmień rodzaj inwestycji lub dopuszczone obszary rynku.")

    bonds = [code for code in PROFILE_FUND_TAGS if code in eligible and code in PROFILE_BOND_SHARES]
    other = [code for code in PROFILE_FUND_TAGS if code in eligible and code not in PROFILE_BOND_SHARES]
    risk_bps = round(PROFILE_LEVELS[level]["target_fraction"] * 10_000)
    if not bonds:
        if level != "high":
            raise ValueError(
                "Przy tej tolerancji szablon przewiduje udział obligacji skarbowych lub korporacyjnych "
                "z wyższą oceną kredytową. Zmień preferencje dotyczące inwestycji i obszarów rynku, "
                "aby dopuścić co najmniej jeden taki subfundusz."
            )
        risk_bps = 10_000
        explanation = (
            "Wybrane filtry zostawiły tylko subfundusze zakwalifikowane do części o większych wahaniach. "
            "Przy wysokiej tolerancji szablon dzieli między nie cały kapitał po równo."
        )
    elif not other:
        risk_bps = 0
        explanation = (
            "Wybrane filtry zostawiły wyłącznie subfundusze obligacji skarbowych "
            "lub obligacji firm z wyższą oceną kredytową. Trafia do nich cały kapitał."
        )
    else:
        explanation = (
            f"Część o większych wahaniach, np. akcje, ma {risk_bps / 100:.0f}% udziału. "
            f"Pozostałe {100 - risk_bps / 100:.0f}% przypada na dopuszczone obligacje skarbowe "
            "i obligacje firm z wyższą oceną kredytową."
        )
    weights = {
        **_allocate_profile_group(other, {}, risk_bps),
        **_allocate_profile_group(bonds, PROFILE_BOND_SHARES, 10_000 - risk_bps),
    }
    return {code: weights[code] for code in PROFILE_FUND_TAGS if code in weights}, explanation


@st.cache_resource(show_spinner=False)
def market_inputs():
    model = config.load("models")
    settings = config.load("backtest")
    funds = load_subfunds()
    returns = prepare_returns(model, settings, funds)
    market = universe.build(funds, returns, model["rebalance"])
    dates = all_dates(returns, model, settings, funds)
    if dates.empty:
        raise ValueError("Projekt nie ma daty z wystarczającą historią do prognozy.")
    return model, settings, market, dates[-1]


@st.cache_data(show_spinner=False)
def monthly_scenarios():
    model, settings, market, date = market_inputs()
    returns, funds = market.view(date)
    settings = {**settings, "risk_forecast": {**settings["risk_forecast"], "conditional_blocks": True}}
    fitted = engine.fit_margins_step(
        date, returns, model, cache_dir=None,
        deterministic=deterministic_tickers(funds), keep_daily=True,
    )
    matrix = lookthrough_matrix(funds, fitted.assets)
    volatility = trailing_market_volatility(returns.loc[fitted.daily_panel.index, fitted.stochastic])
    simulations = engine.simulate_model(
        fitted, "empirical_daily_regime", model, settings, funds,
        daily_forecast=True, volatility=volatility,
    )
    paths = pd.DataFrame(
        subfund_returns(simulations.for_lag(settings["execution_lag"]), matrix),
        columns=matrix.index,
    )
    return paths, matrix


def evaluate_survey(risk, horizon, asset_types, markets):
    if risk is None or horizon is None:
        raise ValueError("Odpowiedz na oba pytania. Potem kliknij „Pokaż portfel i ryzyko”.")
    if not asset_types or not markets:
        raise ValueError("Zaznacz co najmniej jeden rodzaj inwestycji i przynajmniej jeden obszar.")

    levels = tuple(RISK_ANSWERS)
    cap = HORIZONS[horizon][1]
    level = levels[min(levels.index(risk), levels.index(cap))]
    model, _, market, date = market_inputs()
    returns, funds = market.view(date)
    available = covered_subfunds(returns, date, model["rebalance"], funds)
    eligible = eligible_profile_funds(available, asset_types=asset_types, markets=markets)
    weights, reason = profile_allocation(level, eligible)
    paths, matrix = monthly_scenarios()
    if not set(weights).issubset(paths.columns):
        raise ValueError("W ostatniej dacie analizy brakuje scenariuszy dla któregoś z dobranych subfunduszy.")
    portfolio_returns = paths[list(weights)].dot(pd.Series(weights)).to_numpy()
    confidence = model["rebalance"]["es_alpha"]
    var, es, es_se = es_with_se(-portfolio_returns, confidence)
    return {
        "level": level, "capped": level != risk, "reason": reason,
        "date": date, "horizon_days": model["rebalance"]["horizon_days"],
        "weights": weights, "fund_names": {code: funds[code]["name"] for code in weights},
        "returns": portfolio_returns, "matrix": matrix.loc[list(weights)],
        "var": var, "es": es, "es_se": es_se, "confidence": confidence,
    }


def questionnaire():
    result = st.session_state.get("survey_result")
    if result is not None and not st.session_state.get("survey_editing", False):
        render_survey_result(result)
        return

    st.header("Dobierz przykładowy portfel")
    st.write("Odpowiedz na dwa pytania i wybierz rodzaje aktywów, które Cię interesują.")
    saved = st.session_state.get("survey_answers", {})
    defaults = {
            "risk": None,
            "horizon": None,
            "asset_types": [],
            "markets": list(PREFERENCE_MARKETS),
    }
    for field, default in defaults.items():
        key = f"quiz_{field}"
        if key not in st.session_state:
            st.session_state[key] = saved.get(field, default)

    with st.form("survey", enter_to_submit=False):
        left, right = st.columns(2, gap="large")
        with left:
            risk = st.radio(
                "Jakie wahania wartości portfela akceptujesz?", tuple(RISK_ANSWERS),
                index=None, key="quiz_risk",
                format_func=RISK_ANSWERS.__getitem__,
            )
        with right:
            horizon = st.radio(
                "Jak długo planujesz inwestować?", tuple(HORIZONS),
                index=None, key="quiz_horizon",
                format_func=lambda key: HORIZONS[key][0],
                help="Horyzont pomaga dobrać skład. Symulacja ryzyka zawsze obejmuje 21 sesji.",
            )
        assets = st.multiselect(
            "Jakie rodzaje aktywów Cię interesują?",
            tuple(PREFERENCE_ASSETS),
            key="quiz_asset_types",
            format_func=PREFERENCE_ASSETS.__getitem__,
            placeholder="Wybierz co najmniej jeden rodzaj aktywów",
        )
        with st.expander("Dodatkowe preferencje dotyczące rynków"):
            markets = st.multiselect(
                "Jakie obszary rynku dopuszczasz?",
                tuple(PREFERENCE_MARKETS),
                key="quiz_markets",
                format_func=PREFERENCE_MARKETS.__getitem__,
                help="Filtr dotyczy głównej ekspozycji subfunduszu. Spółki i fundusze mogą mieć aktywa w wielu krajach.",
            )
        submit = st.form_submit_button("Pokaż portfel i ryzyko", type="primary")

    if submit:
        st.session_state.pop("survey_result", None)
        st.session_state["survey_answers"] = {
            "risk": risk, "horizon": horizon, "asset_types": assets, "markets": markets,
        }
        try:
            with st.spinner("Dobieramy skład i obliczamy scenariusze ryzyka…"):
                st.session_state["survey_result"] = evaluate_survey(risk, horizon, assets, markets)
        except ValueError as error:
            st.warning(str(error))
        else:
            st.session_state["survey_editing"] = False
            st.rerun()


def render_survey_result(result):
    title, controls = st.columns([3, 1], vertical_alignment="center")
    title.header(f"Profil · {PROFILE_LEVELS[result['level']]['label']}")
    if controls.button("Zmień odpowiedzi"):
        st.session_state["survey_editing"] = True
        st.rerun()
    st.write(result["reason"])
    if result["capped"]:
        st.caption("Zadeklarowany czas inwestycji ograniczył udział segmentów o większych wahaniach.")
    weights = {
        f"{code} · {result['fund_names'][code]}": weight
        for code, weight in result["weights"].items()
    }
    show_profile_result(
        weights=weights, returns=result["returns"], var=result["var"], es=result["es"],
        confidence=result["confidence"], as_of=result["date"],
        horizon_days=result["horizon_days"], capital=EXAMPLE_CAPITAL,
        simulation_label="Losowanie bloków historycznych z uwzględnieniem reżimu zmienności.",
        advanced={
            "Szacowany błąd standardowy ES": f"{result['es_se']:.2%}".replace(".", ","),
            "Konstrukcja portfela": "Udziały instrumentów w każdym subfunduszu są równe. "
            "W grupie obligacji wagi SF10, SF5 i SF6 są proporcjonalne do 3, 2 i 1 "
            "wśród subfunduszy dopuszczonych w ankiecie.",
        },
    )
    with st.expander("Instrumenty w portfelu"):
        matrix = result["matrix"]
        positions = matrix.rename_axis(index="Subfundusz", columns="Instrument").stack().rename("Waga")
        positions = positions[positions.gt(0)].reset_index()
        positions["Waga w całym portfelu"] = positions["Waga"] * positions["Subfundusz"].map(result["weights"])
        positions = positions.rename(columns={"Waga": "Udział w subfunduszu"})
        for column in ("Udział w subfunduszu", "Waga w całym portfelu"):
            positions[column] = positions[column].map(lambda value: f"{value:.2%}".replace(".", ","))
        st.dataframe(positions, hide_index=True)


def _pct(value: float, digits: int = 2) -> str:
    return f"{100 * value:.{digits}f}".replace(".", ",") + "%"


def _loss_text(loss: float) -> str:
    if round(100 * loss, 2) == 0:
        return "0,00%"
    return f"{_pct(abs(loss))} {'straty' if loss > 0 else 'zysku'}"


def _allocation_chart(weights: Mapping[str, float]) -> None:
    shares = pd.DataFrame(
        [(name, weight, _pct(weight)) for name, weight in weights.items() if weight > 0],
        columns=["Subfundusz", "Udział", "Etykieta"],
    ).sort_values("Udział", ascending=False, kind="stable")
    base = alt.Chart(shares).encode(
        x=alt.X("Udział:Q", title=None, axis=None, scale=alt.Scale(domain=[0, 1.18])),
        y=alt.Y("Subfundusz:N", title=None, sort=shares["Subfundusz"].tolist(),
                axis=alt.Axis(labelLimit=210, labelPadding=6, ticks=False, domain=False)),
        tooltip=["Subfundusz:N", alt.Tooltip("Etykieta:N", title="Udział w portfelu")],
    )
    bars = base.mark_bar(color="#2f8279", size=15, cornerRadiusEnd=4)
    labels = base.mark_text(align="left", dx=5).encode(text="Etykieta:N")
    chart = (bars + labels).properties(height=max(70, 28 * len(shares)))
    st.altair_chart(chart.configure_view(stroke=None), width="stretch")


def _distribution_chart(samples: np.ndarray, cutoff: float) -> None:
    low, high = float(samples.min()), float(samples.max())
    if low == high:
        padding = max(abs(low) * 0.005, 0.0005)
        edges = np.array([low - padding, high + padding])
    else:
        edges = np.linspace(low, high, 33)
    if edges[0] < cutoff < edges[-1]:
        edges = np.unique(np.append(edges, cutoff))
    counts, _ = np.histogram(samples, bins=edges)
    bands = pd.DataFrame({
        "Od": edges[:-1],
        "Do": edges[1:],
        "Liczba scenariuszy": counts,
        "Poniżej VaR": edges[1:] <= cutoff,
    })
    bands["Przedział zwrotu"] = [f"{_pct(start)} do {_pct(end)}" for start, end in zip(edges, edges[1:])]
    bars = alt.Chart(bands).mark_bar().encode(
        x=alt.X("Od:Q", title="Stopa zwrotu", axis=alt.Axis(format=".1%", tickCount=6),
                scale=alt.Scale(zero=False)),
        x2="Do:Q",
        y=alt.Y("Liczba scenariuszy:Q", axis=alt.Axis(format="d", tickMinStep=1)),
        color=alt.condition("datum['Poniżej VaR']", alt.value("#b85c32"), alt.value("#2f8279")),
        tooltip=["Przedział zwrotu:N", "Liczba scenariuszy:Q"],
    )
    rule = alt.Chart(pd.DataFrame({"Próg": [cutoff], "Granica zwrotu (VaR)": [_pct(cutoff)]}))
    rule = rule.mark_rule(color="#a66a1e", strokeDash=[5, 3], strokeWidth=2).encode(
        x="Próg:Q", tooltip=["Granica zwrotu (VaR):N"],
    )
    chart = (bars + rule).properties(height=220)
    st.altair_chart(chart.configure_view(stroke=None), width="stretch")


def show_profile_result(
    *,
    weights: Mapping[str, float],
    returns: Iterable[float],
    var: float,
    es: float,
    confidence: float,
    horizon_days: int,
    as_of: date | str,
    capital: float | None = None,
    simulation_label: str | None = None,
    advanced: Mapping[str, object] | None = None,
) -> None:
    """Show fractional weights, returns and loss measures provided by the simulation engine."""
    samples = np.fromiter(returns, dtype=float)
    if not samples.size or not np.isfinite(samples).all() or not np.isfinite([var, es]).all():
        st.warning("Brakuje pełnych wyników symulacji dla tego portfela.")
        return

    st.subheader("Wynik symulacji")
    date_label = as_of.strftime("%d.%m.%Y") if isinstance(as_of, date) else as_of
    scenario_count = f"{len(samples):,}".replace(",", " ")
    st.caption(f"Data analizy {date_label} · {horizon_days} sesji giełdowych · {scenario_count} scenariuszy · PLN")
    cutoff, tail = -var, _pct(1 - confidence, 1)
    left, right = st.columns(2)
    left.metric("Próg ryzyka (VaR)", _loss_text(var), border=True)
    right.metric("Średni wynik w ogonie (ES)", _loss_text(es), border=True)
    st.write(
        f"**VaR** wyznacza granicę najgorszych wyników. **ES** to średni wynik "
        f"w najgorszych {tail} scenariuszy dla tego portfela."
    )
    if capital is not None and abs(capital * es) >= 0.5:
        amount = f"{abs(capital * es):,.0f}".replace(",", " ")
        balance = f"{capital:,.0f}".replace(",", " ")
        outcome = "straty" if es > 0 else "zysku"
        st.caption(f"Przy przykładowym kapitale {balance} zł ES odpowiada ok. {amount} zł {outcome}.")

    if np.ptp(samples) <= 1e-12:
        st.caption("Dla tego składu model przyjmuje taki sam zwrot w każdym scenariuszu.")

    st.subheader("Skład portfela")
    _allocation_chart(weights)

    st.subheader("Rozkład możliwych zwrotów")
    _distribution_chart(samples, cutoff)
    st.caption(
        "Scenariusz to jeden możliwy wynik w modelu. Słupki zliczają wyniki w kolejnych przedziałach. "
        "Przerywana linia oznacza próg VaR. Gorsze wyniki leżą po jej lewej stronie."
    )

    with st.expander("Szczegóły symulacji"):
        if simulation_label:
            st.write(simulation_label)
        st.write(f"Poziom ufności dla VaR i ES wynosi {_pct(confidence, 1)}.")
        st.write(
            f"Średni zwrot to {_pct(samples.mean())}. "
            f"Stratą kończy się {_pct((samples < 0).mean(), 1)} scenariuszy."
        )
        st.caption("Model korzysta z danych historycznych. Wyniki są podane przed kosztami transakcyjnymi. Przykład ma charakter edukacyjny.")
        for label, value in (advanced or {}).items():
            st.markdown(f"**{label}**")
            st.write(value)


def _research_percent(fraction):
    return f"{fraction:.2%}".replace(".", ",")


@st.cache_data(show_spinner=False)
def _research_risk_comparison(sample):
    path = ROOT / "artifacts" / "reports" / f"risk-replay-{sample}-1000" / "forecasts.csv"
    columns = ["model", "strategy", "profile", "date", "loss", *[f"var_{m}" for m in RESEARCH_METHODS]]
    stored = pd.read_csv(path, sep=";", decimal=",", usecols=columns)
    model_rows = stored.loc[stored["model"].ne("-")]
    rates = {method: model_rows["loss"].gt(model_rows[f"var_{method}"]).mean()
             for method in RESEARCH_METHODS}
    return rates, model_rows["date"].nunique()


@st.cache_data(show_spinner=False)
def _research_archive(table, filters):
    path = ROOT / "artifacts" / "backtest" / RESEARCH_RUN_ID / f"{table}.parquet"
    return pd.read_parquet(path, filters=filters)


def render_research_tab(profile_code="P3"):
    """Show published strategy histories and the like-for-like risk replay."""
    st.header("Badanie i wyniki")
    st.write("Zobacz, jak sprawdzały się prognozy ryzyka i jak radziły sobie portfele w badaniu historycznym.")
    sample_col, comparator_col = st.columns(2)
    sample = sample_col.selectbox("Okres badania", list(RESEARCH_SAMPLES), format_func=RESEARCH_SAMPLES.get,
                                  key="research_sample")
    profile_code = profile_code if profile_code in ("P1", "P2", "P3", "P4", "P5") else "P3"
    portfolio_options = {
        f"rvine|ce_dep|{profile_code}|base": f"Strategia projektu · {profile_code}",
        "-|idx_spx|ALL|base": "S&P 500 (SPY)",
        "-|idx_wig20|ALL|base": "WIG20TR",
    }
    picked = comparator_col.selectbox("Co porównać z równymi wagami?", list(portfolio_options),
                                      format_func=portfolio_options.get, key="research_comparator")

    st.subheader("Jak często strata przekraczała próg VaR?")
    rates, months = _research_risk_comparison(sample)
    for column, (method, name) in zip(st.columns(3), RESEARCH_METHODS.items()):
        column.metric(name, _research_percent(rates[method]), border=True)
    st.caption(f"Przekroczenia VaR 97,5% w {months} miesiącach. Nominalny odsetek to 2,5%.")
    st.write("Każdą metodę sprawdzono na tych samych zapisanych portfelach modelowych. Metody blokowe przeliczono "
             "przy 1000 scenariuszy na datę.")
    st.caption("Wariant z reżimem zmienności wybrano po obejrzeniu wyników okresu testowego.")

    st.subheader("Jak zmieniała się wartość portfeli?")
    labels = {"-|ew|ALL|base": "Równe wagi", picked: portfolio_options[picked]}
    filters = [("sample", "=", sample), ("sid", "in", list(labels))]
    periods = _research_archive("periods", filters).dropna(subset=["r_net"]).sort_values("date")
    curves, stats = [], []
    for sid, rows in periods.groupby("sid", sort=False):
        monthly = rows["r_net"]
        curves.append(pd.DataFrame({
            "Data": [rows["date"].iloc[0], *rows["end"]],
            "Wartość": [100.0, *(100 * (1 + monthly).cumprod())], "Portfel": labels[sid],
        }))
        stats.append({"Portfel": labels[sid], "Zwrot roczny": _research_percent(metrics.annual_return(monthly)),
                      "Największy spadek od szczytu": _research_percent(metrics.max_drawdown(monthly))})
    if curves:
        line = alt.Chart(pd.concat(curves, ignore_index=True)).mark_line(strokeWidth=2.4).encode(
            x=alt.X("Data:T", title=None), y=alt.Y("Wartość:Q", title="Wartość od startu 100",
                                                  scale=alt.Scale(zero=False)),
            color=alt.Color("Portfel:N", scale=alt.Scale(range=["#187761", "#A23F1D"]),
                            legend=alt.Legend(orient="bottom")), strokeDash=alt.StrokeDash("Portfel:N", legend=None),
            tooltip=["Portfel:N", alt.Tooltip("Data:T", format="%d.%m.%Y"),
                     alt.Tooltip("Wartość:Q", format=".2f")],
        ).properties(height=260).configure_view(stroke=None)
        st.altair_chart(line, width="stretch")
        st.dataframe(pd.DataFrame(stats), hide_index=True)
        st.caption("Start od 100, miesięczne zwroty netto w PLN. Obsunięcie to spadek od wcześniejszego szczytu.")
        if picked.startswith("rvine|"):
            st.caption(f"Strategia projektu korzysta z archiwalnych wag dla profilu {profile_code} i modelu R-vine. "
                       "To porównanie historyczne strategii. Portfel z ankiety ma wagi wyliczone według odrębnej reguły.")
    else:
        st.info("W archiwum brakuje zwrotów dla tego wyboru.")

    with st.expander("Dane i metoda porównania"):
        st.markdown(
            f"Wyniki pochodzą z archiwum `{RESEARCH_RUN_ID}`. Bloki zachowują kolejność kilku sesji, "
            "a wariant zmienności uwzględnia, czy okno danych kończyło się okresem większych wahań. "
            "Straty porównane z VaR są brutto. Ujemny próg VaR może zostać przekroczony również przy słabszym zysku."
        )
        if picked.startswith("rvine|"):
            st.caption("Strategia projektu dobierała wagi przez maksymalizację ekwiwalentu pewności "
                       "z karą za wspólne spadki. Zależności między aktywami modelowano kopułą R-vine.")
        fit = _research_archive("dependence_ranking", [("sample", "=", sample)])
        fit["model"] = fit["model"].map(RESEARCH_MODELS).fillna(fit["model"])
        st.dataframe(fit[["model", "bic", "ls_mean"]].round(2).rename(
            columns={"model": "Model zależności", "bic": "BIC", "ls_mean": "Log-score"}), hide_index=True)
        st.caption("BIC porównuje dopasowanie i złożoność modelu. Log-score ocenia prognozowany rozkład na danych.")
        st.markdown("[Metodyka projektu](https://github.com/michalmarchwiak/bsc-project/blob/main/docs/backtest.md)")


def main():
    st.set_page_config(page_title="Laboratorium portfela", layout="wide")
    st.html("""
      <style>
      .block-container { max-width: 1080px; padding-top: 3.75rem; }
      .portfolio-intro {
        background: #153c35; color: #f7f9f5; border-radius: 20px;
        padding: clamp(20px, 4vw, 42px); margin-bottom: 1.15rem;
      }
      .portfolio-intro h1 {
        margin: 0 0 .4rem; padding: 0; color: inherit;
        font-size: clamp(2rem, 5vw, 3.2rem); letter-spacing: -.035em; line-height: 1.1;
      }
      .portfolio-intro p { margin: 0; color: #ddebe4; max-width: 56ch; }
      button[data-testid="stBaseButton-primaryFormSubmit"] {
        background: #176358; border-color: #176358; color: #fff;
      }
      button[data-testid="stBaseButton-primaryFormSubmit"]:hover {
        background: #124d45; border-color: #124d45; color: #fff;
      }
      </style>
      <section class="portfolio-intro">
        <h1>Laboratorium portfela</h1>
        <p>Sprawdź, jak przykładowy portfel z subfunduszy projektu może się zachować w ciągu 21 sesji.</p>
      </section>
    """)
    view = st.segmented_control(
        "Widok aplikacji", ("Dobierz portfel", "Wyniki badania"),
        default="Dobierz portfel", label_visibility="collapsed",
    )
    try:
        if view == "Dobierz portfel":
            questionnaire()
        elif view == "Wyniki badania":
            result = st.session_state.get("survey_result")
            reference = PROFILE_LEVELS[result["level"]]["research_profile"] if result else "P3"
            render_research_tab(reference)
    except FileNotFoundError:
        st.error("Brakuje danych projektu. Uruchom aplikację w głównym folderze pobranego repozytorium.")


if __name__ == "__main__":
    main()