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


RUN = "7d0ff370e76f"
SAMPLES = {"holdout": "Próba testowa (hold-out)", "calibration": "Próba kalibracyjna"}
METHODS = {
    "regime": "Bloki z reżimem zmienności",
    "blocks1": "Bloki bez reżimu",
    "old": "Scenariusze alokacyjne",
}
STRATEGIES = {
    "ce_dep": "Ekwiwalent pewności z karą ogonową",
    "ce": "Ekwiwalent pewności",
    "maxret_es": "Maksymalny zwrot przy limicie ES",
    "min_es": "Minimalny ES",
    "ew": "Równe wagi",
    "mv_hist": "Średnia–wariancja",
    "idx_spx": "S&P 500 (SPY)",
    "idx_wig20": "WIG20TR",
}
MODELS = {
    "rvine": "R-vine", "cvine": "C-vine", "dvine": "D-vine", "gauss": "Gauss",
    "student_t": "t-Studenta", "indep": "Niezależność", "empirical": "Empiryczny",
}
COLORS = ["#147765", "#BA542A", "#3060A0", "#75578B"]


def pct(value, digits=2):
    return f"{100 * value:.{digits}f}".replace(".", ",") + "%"


@st.cache_data(show_spinner=False)
def fund_names():
    return {code: item["name"] for code, item in load_subfunds().items()}


def fund_label(code):
    base = code.removesuffix("_OV")
    suffix = " + opcje" if base != code else ""
    return f"{base} · {fund_names().get(base, base)}{suffix}"


def series_label(row):
    strategy = row["strategy"]
    base = strategy.removesuffix("_ov")
    parts = [STRATEGIES.get(base, base) + (" + opcje" if base != strategy else "")]
    if row["profile"] != "ALL":
        parts.append(row["profile"])
    if row["model"] != "-":
        parts.append(MODELS.get(row["model"], row["model"]))
    return " · ".join(parts)


def chart(spec):
    st.altair_chart(spec.configure_view(stroke=None), width="stretch")


@st.cache_resource(show_spinner=False)
def model_data():
    model, settings = config.load("models"), config.load("backtest")
    funds = load_subfunds()
    returns = prepare_returns(model, settings, funds)
    market = universe.build(funds, returns, model["rebalance"])
    return model, settings, market, tuple(all_dates(returns, model, settings, funds))


@st.cache_data(show_spinner=False, max_entries=3)
def monthly_scenarios(date, method, internal):
    model, settings, market, _ = model_data()
    returns, funds = market.view(date)
    settings = {**settings, "risk_forecast": dict(settings["risk_forecast"])}
    settings["risk_forecast"]["conditional_blocks"] = True

    fitted = engine.fit_margins_step(
        date, returns, model, cache_dir=None,
        deterministic=deterministic_tickers(funds), keep_daily=True,
    )
    matrix = lookthrough_matrix(funds, fitted.assets)

    if internal is not None:
        weights = internal.pivot(index="subfund", columns="ticker", values="w_sf")
        weights = weights.reindex(columns=matrix.columns, fill_value=0).fillna(0)
        if not np.allclose(weights.sum(axis=1), 1.0, atol=1e-6, rtol=0):
            raise ValueError("Skład ze strategii zawiera instrumenty niedostępne w tej dacie.")
        if not set(weights.index).issubset(matrix.index) or (
            (weights > 0) & (matrix.loc[weights.index] == 0)
        ).any().any():
            raise ValueError("Skład ze strategii nie odpowiada dostępnemu uniwersum subfunduszy.")
        matrix = weights

    volatility = None
    if method == "regime":
        volatility = trailing_market_volatility(
            returns.loc[fitted.daily_panel.index, fitted.stochastic]
        )
    model_name = "empirical_daily_regime" if method == "regime" else "empirical_daily_blocks"
    simulated = engine.simulate_model(
        fitted, model_name, model, settings, funds,
        daily_forecast=True, volatility=volatility,
    )
    paths = pd.DataFrame(
        subfund_returns(simulated.for_lag(settings["execution_lag"]), matrix),
        columns=matrix.index,
    )
    constituents = matrix.rename_axis(index="subfund", columns="ticker").stack()
    constituents = constituents.rename("waga").reset_index()
    return paths, constituents[constituents["waga"] > 0], model["rebalance"]


def enter_weights(selected, name):
    values = {}
    with st.container(border=True):
        st.markdown(f"**Portfel {name}**")
        for code in selected:
            values[code] = st.number_input(
                f"Waga {code} w portfelu {name} (%)", 0.0, 100.0,
                0.0, 1.0, format="%.2f", help=fund_names()[code],
            ) / 100
        total = sum(values.values())
        st.progress(min(1.0, total), text=f"Suma wag · {pct(total)}")
    return values


def show_portfolio():
    st.header("Własny portfel")
    st.write("Wybierz subfundusze i wpisz, jaki procent kapitału przypada na każdy z nich.")

    model, _, market, dates = model_data()
    if not dates:
        st.warning("W danych brakuje dat z wystarczającą historią do prognozy.")
        return

    left, right = st.columns([1, 1.2], gap="medium")
    with left:
        date = st.selectbox(
            "Data prognozy", dates, index=len(dates) - 1,
            format_func=lambda value: value.strftime("%d.%m.%Y"),
        )
        returns, funds = market.view(date)
        codes = covered_subfunds(returns, date, model["rebalance"], funds)
        selected = st.multiselect(
            "Subfundusze", list(codes), format_func=fund_label,
            placeholder="Wybierz subfundusze",
        )
        rule = st.radio(
            "Udziały instrumentów wewnątrz subfunduszu",
            ("Równe udziały instrumentów", "Skład z wybranej strategii"), index=None,
        )
        candidate = None
        if rule == "Skład z wybranej strategii":
            saved = history_catalog()
            saved = saved[
                ~saved["strategy"].str.endswith("_ov")
                & ~saved["strategy"].str.startswith("idx_")
            ]
            names = {row["sid"]: series_label(row) for row in saved.to_dict("records")}
            candidate = st.selectbox(
                "Wariant ze zrealizowanego backtestu", list(names), index=None,
                format_func=names.get, placeholder="Wybierz wariant",
            )
        method = st.selectbox("Metoda prognozy", ("regime", "blocks1"), format_func=METHODS.get)
        amount = st.number_input(
            "Kapitał do przeliczenia (PLN)", min_value=1.0, value=10_000.0, step=1_000.0,
        )

    with right:
        if not selected:
            st.info("Wybierz co najmniej jeden subfundusz. Tutaj pojawią się pola wag.")
            return
        compare = st.toggle("Porównaj z drugim zestawem swoich wag")
        portfolios = {"A": enter_weights(selected, "A")}
        if compare:
            portfolios["B"] = enter_weights(selected, "B")

        valid = all(abs(sum(values.values()) - 1) <= 1e-8 for values in portfolios.values())
        ready = valid and (rule == "Równe udziały instrumentów" or candidate is not None)
        submit = st.button("Oblicz ryzyko portfela", type="primary", disabled=not ready)
        if not ready:
            st.caption(
                "W każdym portfelu wpisz wagi sumujące się do 100% "
                "i wybierz regułę udziałów instrumentów."
            )

    positive = {
        code for values in portfolios.values() for code, weight in values.items() if weight > 0
    }
    request = (date, method, rule, candidate, tuple(tuple(w.items()) for w in portfolios.values()))
    if submit:
        internal = None
        if candidate is not None:
            internal = archived_tickers(candidate, date)
            internal = internal[internal["subfund"].isin(positive)]
            if not positive.issubset(internal["subfund"]):
                st.warning(
                    "W tym wariancie brakuje składu dla wszystkich wybranych SF w podanej dacie. "
                    "Wybierz inny wariant lub równe udziały instrumentów."
                )
                return
        with st.spinner("Generowanie scenariuszy na podstawie wcześniejszych danych…"):
            paths, constituents, setup = monthly_scenarios(date, method, internal)
        missing = positive.difference(paths.columns)
        if missing:
            st.warning("W tej dacie brakuje scenariuszy dla: " + ", ".join(sorted(missing)) + ".")
            return
        st.session_state["simulation"] = (request, paths, constituents, setup)

    cached = st.session_state.get("simulation")
    if cached is None:
        return
    if cached[0] != request:
        st.info("Ustawienia zmieniły się. Przelicz portfel, aby zobaczyć bieżący wynik.")
        return
    _, paths, constituents, setup = cached
    show_risk(date, paths, constituents, setup, portfolios, amount)


def show_risk(date, paths, constituents, setup, portfolios, amount):
    alpha = setup["es_alpha"]
    losses, thresholds, details = {}, [], []
    st.subheader("Ryzyko miesięczne")
    st.caption(f"{date:%d.%m.%Y} · {setup['horizon_days']} sesji · {len(paths)} scenariuszy · PLN")
    st.caption("Prognoza brutto, przed uwzględnieniem kosztów transakcyjnych.")

    for name, weights in portfolios.items():
        returns = paths @ pd.Series(weights).reindex(paths.columns, fill_value=0)
        losses[name] = -returns.to_numpy()
        var, es, es_se = es_with_se(losses[name], alpha)

        summary = {
            f"VaR {pct(alpha, 1)}": pct(var),
            f"ES {pct(alpha, 1)}": pct(es),
            "Średni zwrot": pct(returns.mean()),
            "Scenariusze ze stratą": pct((returns < 0).mean(), 1),
        }
        st.markdown(f"**Portfel {name}**")
        for column, (label, value) in zip(st.columns(4), summary.items()):
            column.metric(label, value, border=True)

        if es > 0:
            converted = f"{amount * es:,.0f}".replace(",", " ")
            st.info(
                f"W najgorszych {pct(1 - alpha, 1)} scenariuszy średnia strata to "
                f"**{pct(es)}**, czyli około **{converted} zł** dla wpisanego kapitału."
            )
        else:
            st.info(f"Średni zwrot w najgorszych {pct(1 - alpha, 1)} scenariuszy wynosi **{pct(-es)}**.")

        thresholds.append({"Portfel": name, "VaR": var})
        details.append({
            "Portfel": name, "VaR": var, "ES": es, "Błąd standardowy ES": es_se,
            "Średni zwrot": returns.mean(), "Zmienność": returns.std(ddof=1),
            "Udział scenariuszy ze stratą": (returns < 0).mean(),
        })

    if len(details) == 2:
        delta = details[1]["ES"] - details[0]["ES"]
        st.write(f"Różnica ES portfela B względem A wynosi **{100 * delta:+.2f} p.p.**")

    edges = np.histogram_bin_edges(np.concatenate(list(losses.values())), bins=45)
    bands = pd.concat([
        pd.DataFrame({
            "Od": edges[:-1], "Do": edges[1:],
            "Scenariusze": np.histogram(values, bins=edges)[0], "Portfel": name,
        })
        for name, values in losses.items()
    ])
    color = alt.Color("Portfel:N", scale=alt.Scale(range=COLORS))
    bars = alt.Chart(bands).mark_bar(opacity=.58).encode(
        x=alt.X("Od:Q", title="Strata w symulacji", axis=alt.Axis(format=".0%")), x2="Do:Q",
        y=alt.Y("Scenariusze:Q", stack=None), color=color,
        tooltip=["Portfel:N", alt.Tooltip("Od:Q", format=".2%"),
                 alt.Tooltip("Do:Q", format=".2%"), "Scenariusze:Q"],
    )
    rules = alt.Chart(pd.DataFrame(thresholds)).mark_rule(strokeDash=[5, 4], strokeWidth=2).encode(
        x="VaR:Q", color=color, tooltip=["Portfel:N", alt.Tooltip("VaR:Q", format=".2%")],
    )
    chart((bars + rules).properties(height=280))
    st.caption("Linie przerywane wyznaczają progi VaR. Ujemna strata oznacza zysk.")

    with st.expander("Instrumenty, korelacje i pobranie wyniku"):
        ids = [code for code in portfolios["A"] if code in paths]
        holdings = constituents[constituents["subfund"].isin(ids)].copy()
        for name, weights in portfolios.items():
            holdings[f"Udział w portfelu {name}"] = (
                holdings["subfund"].map(weights) * holdings["waga"]
            ).map(pct)
        holdings["waga"] = holdings["waga"].map(pct)
        st.dataframe(
            holdings.rename(columns={
                "subfund": "Subfundusz", "ticker": "Instrument", "waga": "Udział w subfunduszu",
            }), hide_index=True,
        )
        st.markdown("**Korelacje symulowanych zwrotów subfunduszy**")
        st.dataframe(paths[ids].corr().round(3))
        st.caption(
            "Dodatnia korelacja wskazuje tendencję do ruchu w tę samą stronę. "
            "Puste pole przy stałej stopie oznacza, że korelacji nie da się wyznaczyć."
        )
        report = pd.DataFrame(details).assign(data=str(date.date()), sesje=setup["horizon_days"])
        st.download_button(
            "Pobierz wyniki (CSV)", report.to_csv(index=False, sep=";", decimal=","),
            file_name="ryzyko-portfela.csv", mime="text/csv",
        )


def history_table(name, columns=None, filters=None):
    path = ROOT / "artifacts" / "backtest" / RUN / f"{name}.parquet"
    return pd.read_parquet(path, columns=columns, filters=filters)


@st.cache_data(show_spinner=False)
def history_catalog():
    keys = ["sid", "model", "strategy", "profile", "variant"]
    return history_table("periods", keys, [("variant", "=", "base")]).drop_duplicates()


def archived_tickers(sid, date):
    model, strategy, profile, _ = sid.split("|")
    filters = [
        ("model", "=", model), ("strategy", "=", strategy), ("profile", "=", profile),
        ("date", "=", pd.Timestamp(date)),
    ]
    return history_table("weights_tickers", ["subfund", "ticker", "w_sf", "x"], filters)


@st.cache_data(show_spinner=False)
def replay_rows(sample):
    folder = ROOT / "artifacts" / "reports" / f"risk-replay-{sample}-1000"
    rows = pd.read_csv(folder / "forecasts.csv", sep=";", decimal=",", parse_dates=["date"])
    rows["sid"] = rows[["model", "strategy", "profile", "variant"]].agg("|".join, axis=1)
    return rows


def replay_summary(sample, sids=None):
    rows = replay_rows(sample)
    rows = rows[rows["model"].ne("-")] if sids is None else rows[rows["sid"].isin(sids)]
    if rows.empty:
        return pd.DataFrame()
    summary = []
    shared = rows.loc[rows[[f"es_{method}" for method in METHODS]].gt(0).all(axis=1)]
    for method, name in METHODS.items():
        excess = rows["loss"] - rows[f"var_{method}"]
        hits = excess.gt(0)
        score = 0.975 * excess.clip(lower=0) - 0.025 * excess.clip(upper=0)
        var, es = shared[f"var_{method}"], shared[f"es_{method}"]
        fz0 = (shared["loss"] - var).clip(lower=0) / (0.025 * es) + var / es + np.log(es) - 1
        summary.append({
            "Metoda": name, "Prognozy": len(rows), "Przekroczenia": int(hits.sum()),
            "Odsetek": pct(hits.mean()), "Oczekiwane": round(0.025 * len(rows), 2),
            "Przy stracie": int((hits & rows["loss"].gt(0)).sum()),
            "Przy zysku": int((hits & rows["loss"].lt(0)).sum()),
            "Strata kwantylowa VaR": round(score.mean(), 5), "FZ0": round(fz0.mean(), 4),
        })
    return pd.DataFrame(summary)


def show_history():
    st.header("Strategie i backtest")
    st.write("Porównaj zapisane strategie i benchmarki na tych samych miesiącach.")
    sample_col, profile_col = st.columns(2)
    sample = sample_col.selectbox("Okres badania", tuple(SAMPLES), format_func=SAMPLES.get)
    profile = profile_col.selectbox("Profil portfela", ("Wszystkie", "P1", "P2", "P3", "P4", "P5"))
    saved = history_catalog()
    if profile != "Wszystkie":
        saved = saved[saved["profile"].isin([profile, "ALL"])]
    labels = {row["sid"]: series_label(row) for row in saved.to_dict("records")}
    sids = st.multiselect(
        "Warianty do porównania", sorted(labels, key=labels.get), format_func=labels.get,
        max_selections=4, placeholder="Wyszukaj strategię, model lub indeks",
    )
    if not sids:
        st.info("Wybierz portfel. Jako punkt odniesienia możesz dodać równe wagi, S&P 500 lub WIG20TR.")
        with st.expander("Porównanie prognoz wszystkich portfeli modelowych"):
            st.dataframe(replay_summary(sample), hide_index=True)
        return

    months = history_table("periods", filters=[("sid", "in", sids), ("sample", "=", sample)])
    paths, stats = [], []
    for sid, period in months.sort_values("date").groupby("sid"):
        r = period["r_net"].dropna()
        if r.empty:
            continue
        paths.append(pd.DataFrame({
            "Data": [period["date"].iloc[0], *period.loc[r.index, "end"]],
            "Wartość": [100, *(100 * (1 + r).cumprod())], "Portfel": labels[sid],
        }))
        stats.append({
            "Portfel": labels[sid], "Miesiące": len(r), "Zwrot roczny": pct(metrics.annual_return(r)),
            "Największy spadek od szczytu": pct(metrics.max_drawdown(r)),
        })
    if not paths:
        st.info("Brakuje miesięcznych wyników dla tego wyboru.")
        return

    st.subheader("Wartość portfela w czasie")
    chart(alt.Chart(pd.concat(paths, ignore_index=True)).mark_line(strokeWidth=2.5).encode(
        x="Data:T", y=alt.Y("Wartość:Q", scale=alt.Scale(zero=False)), color="Portfel:N",
        tooltip=["Portfel:N", alt.Tooltip("Data:T", format="%d.%m.%Y"),
                 alt.Tooltip("Wartość:Q", format=".2f")],
    ).properties(height=280))
    st.caption("Start od 100, miesięczne zwroty netto w PLN. Zwrot roczny jest przeliczony na wspólną skalę.")
    st.dataframe(pd.DataFrame(stats), hide_index=True)

    focus = st.selectbox("Portfel do szczegółowego podglądu", sids, format_func=labels.get)
    dates = sorted(months.loc[months["sid"].eq(focus), "date"].unique(), reverse=True)
    if dates:
        with st.expander("Subfundusze i instrumenty w portfelu"):
            date = st.selectbox(
                "Data decyzji", dates, format_func=lambda d: pd.Timestamp(d).strftime("%d.%m.%Y"),
            )
            allocation = history_table(
                "weights_W", ["subfund", "weight"],
                [("sid", "=", focus), ("date", "=", pd.Timestamp(date))],
            )
            if allocation.empty:
                st.caption("Indeksy odniesienia mają własny skład. Podział na SF1–SF10 dotyczy portfeli projektu.")
            else:
                allocation["Subfundusz"] = allocation["subfund"].map(fund_label)
                chart(alt.Chart(allocation).mark_bar().encode(
                    x=alt.X("weight:Q", title="Udział w portfelu", axis=alt.Axis(format=".0%")),
                    y=alt.Y("Subfundusz:N", sort="-x", title=None),
                ).properties(height=max(100, 19 * len(allocation))))
                tickers = archived_tickers(focus, date).sort_values("x", ascending=False)
                st.dataframe(
                    tickers.assign(w_sf=tickers["w_sf"].map(pct), x=tickers["x"].map(pct)).rename(
                        columns={"subfund": "Subfundusz", "ticker": "Instrument",
                                 "w_sf": "Udział w SF", "x": "Udział w portfelu"},
                    ), hide_index=True,
                )

    st.subheader("Czy prognozy ryzyka zgadzały się z historią?")
    compared = replay_summary(sample, sids)
    history = replay_rows(sample)
    history = history[history["sid"].eq(focus)]
    if compared.empty:
        st.caption("Wybrane indeksy odniesienia mają zapisane zwroty miesięczne, a prognozy dotyczą portfeli projektu.")
    else:
        st.dataframe(compared, hide_index=True)
        if history.empty:
            st.caption("Wybierz portfel projektu w podglądzie, aby zobaczyć jego prognozy w czasie.")
        else:
            method = st.selectbox("Metoda prognozy na wykresie", tuple(METHODS), format_func=METHODS.get)
            lines = history[["date", "loss", f"var_{method}", f"es_{method}"]].set_axis(
                ["Data", "Rzeczywista strata brutto", "VaR", "ES"], axis=1,
            ).melt(id_vars="Data", var_name="Miara", value_name="Wartość")
            chart(alt.Chart(lines).mark_line().encode(
                x="Data:T", color="Miara:N",
                y=alt.Y("Wartość:Q", title="Odsetek wartości portfela", axis=alt.Axis(format=".0%")),
                tooltip=[alt.Tooltip("Data:T", format="%d.%m.%Y"), "Miara:N",
                         alt.Tooltip("Wartość:Q", format=".2%")],
            ).properties(height=260))
    st.caption(
        f"Archiwum {RUN}. Metody blokowe porównano na zapisanych wagach przy 1000 scenariuszy na datę. "
        "Prognozy i rzeczywiste straty odnoszą się do stóp brutto, a wykres wartości portfela do stóp netto. "
        "Oczekiwany odsetek to 2,5%. Przekroczenie przy zysku jest możliwe, gdy prognozowany VaR jest ujemny."
    )


def show_method():
    st.header("Metoda i dane")
    st.markdown("""
    **VaR** to próg straty. Przy 97,5% model szacuje, że około 2,5% scenariuszy go przekroczy.
    **Expected Shortfall** to średnia strata w najgorszych 2,5% scenariuszy.

    **Dobór wag w badaniu.** Kopuły opisują wspólne ruchy instrumentów. Scenariusze z kopuł
    pomagają wyznaczyć wagi strategii, które możesz porównać w backteście.

    **Prognoza ryzyka.** Własny portfel korzysta z miesięcznego generatora projektu. Losuje
    pięciosesyjne bloki historycznych szoków i odtwarza zmienność GARCH. Wariant z reżimem
    częściej wykorzystuje bloki z wysoką zmiennością, gdy taka zmienność występuje na koniec okna.
    """)
    sample = st.selectbox("Próba do porównania metod", tuple(SAMPLES), format_func=SAMPLES.get)
    st.subheader("Trafność prognoz w całym badaniu")
    st.dataframe(replay_summary(sample), hide_index=True, width="stretch")
    st.caption("Nominalny odsetek przekroczeń to 2,5%. Wariant reżimu wybrano po obejrzeniu wyników hold-outu.")

    with st.expander("Modele zależności i profile"):
        fit = pd.read_parquet(
            ROOT / "artifacts" / "backtest" / RUN / "dependence_ranking.parquet",
            filters=[("sample", "=", sample)],
        )
        fit["model"] = fit["model"].map(MODELS).fillna(fit["model"])
        st.dataframe(
            fit[["model", "bic", "ls_mean", "avg_rank_ce"]].round(3).rename(columns={
                "model": "Model", "bic": "BIC", "ls_mean": "Log-score", "avg_rank_ce": "Miejsce według CE",
            }), hide_index=True,
        )
        st.caption("BIC uwzględnia złożoność modelu. Log-score ocenia prognozy, a CE ocenia wynik portfela.")
        st.dataframe(pd.DataFrame([
            {"Profil": code, "Nazwa": p["name"], "Awersja do ryzyka": p["gamma"]}
            for code, p in config.load("profiles")["profiles"].items()
        ]), hide_index=True)
    st.markdown("[Metodyka projektu](https://github.com/michalmarchwiak/bsc-project/blob/main/docs/backtest.md)")


def main():
    st.set_page_config(page_title="Laboratorium portfela", layout="wide")
    st.html("""
        <style>
        .block-container { max-width: 1240px; padding-top: 4.25rem; }
        .intro-portfolio { background: #153C35; color: #F7F9F5;
            border-radius: 20px; padding: clamp(22px, 3.5vw, 42px); margin-bottom: 1rem; }
        .intro-portfolio h1 { color: inherit; margin: 0 0 .25em; padding: 0;
            font-size: clamp(2rem, 5vw, 3.4rem); line-height: 1.08; letter-spacing: -.035em; }
        .intro-portfolio p { color: #DCEBE4; margin: 0; max-width: 600px; }
        </style>
        <section class="intro-portfolio">
            <h1>Laboratorium portfela</h1>
            <p>Ułóż własny portfel z subfunduszy SF1–SF10 i sprawdź jego miesięczne
               ryzyko w PLN. Porównaj strategie na wynikach badania historycznego.</p>
        </section>
    """)
    views = {
        "Własny portfel": show_portfolio,
        "Strategie i backtest": show_history,
        "Metoda i dane": show_method,
    }
    choice = st.segmented_control("Widok", tuple(views), default="Własny portfel",
                                  label_visibility="collapsed")
    if choice is None:
        return
    try:
        views[choice]()
    except FileNotFoundError as error:
        st.error(f"Brakuje pliku z repozytorium: {error.filename or error}. Sprawdź, czy pobrano cały projekt.")
    except ValueError as error:
        st.error(str(error))


if __name__ == "__main__":
    main()