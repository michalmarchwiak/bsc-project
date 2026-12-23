"""Małe pliki, które zostają w Gicie: dane aplikacji Streamlit i wykres do README.

Wejście (poza Gitem, ``python -m pipelines.results_archive fetch``): ``artifacts/backtest/<run_id>/`` i
``artifacts/reports/risk-replay-10000/forecasts.csv`` (``pipelines.replay_option_risk``).
Wyjście: ``artifacts/app/{periods,dependence_ranking}.parquet``, ``artifacts/app/risk_rates.csv``,
``figures/backtest/readme_growth.png``.

    python -m pipelines.publish_summary
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from pf import ROOT  # noqa: E402

RUN_ID = "dd3f6223383c"
APP_DIR = ROOT / "artifacts" / "app"
REPLAY = ROOT / "artifacts" / "reports" / "risk-replay-10000" / "forecasts.csv"
METHODS = ("old", "blocks1", "regime")
SERIES = [f"rvine|ce_dep|P{i}|base" for i in range(1, 6)] + [
    "-|ew|ALL|base", "-|idx_spx|ALL|base", "-|idx_wig20|ALL|base"]
CHART = {"rvine|ce_dep|P3|base": ("R-vine strategy (P3)", "#257de0"),
         "-|ew|ALL|base": ("Equal weights", "#f47230"),
         "-|idx_spx|ALL|base": ("S&P 500 (SPY)", "#00b894")}


def app_data() -> pd.DataFrame:
    run = ROOT / "artifacts" / "backtest" / RUN_ID
    APP_DIR.mkdir(parents=True, exist_ok=True)
    periods = pd.read_parquet(run / "periods.parquet", columns=["sample", "sid", "date", "end", "r_net"],
                              filters=[("sid", "in", SERIES)]).reset_index(drop=True)
    periods.to_parquet(APP_DIR / "periods.parquet")
    ranking = pd.read_parquet(run / "dependence_ranking.parquet", columns=["sample", "model", "bic", "ls_mean"])
    ranking.to_parquet(APP_DIR / "dependence_ranking.parquet")
    replay = pd.read_csv(REPLAY, sep=";", decimal=",")
    replay = replay[replay["model"] != "-"]
    rows = [{"sample": sample, "method": m, "rate": g["loss"].gt(g[f"var_{m}"]).mean(), "months": g["date"].nunique()}
            for sample, g in replay.groupby("sample") for m in METHODS]
    pd.DataFrame(rows).to_csv(APP_DIR / "risk_rates.csv", index=False)
    return periods


def growth_chart(periods: pd.DataFrame) -> None:
    ink, muted = "#0b0b0b", "#52514e"
    fig, ax = plt.subplots(figsize=(9, 4.6), dpi=160, facecolor="#ffffff")
    ax.set_facecolor("#ffffff")
    holdout = periods.loc[periods["sample"] == "holdout", "date"].min()
    for sid, (label, color) in CHART.items():
        g = periods[(periods["sid"] == sid) & periods["r_net"].notna()].sort_values("date")
        wealth = pd.Series([1.0, *(1 + g["r_net"]).cumprod()], index=[g["date"].iloc[0], *g["end"]])
        ax.plot(wealth.index, wealth, color=color, lw=2, label=label)
        ax.annotate(f"{wealth.iloc[-1]:.1f}×", (wealth.index[-1], wealth.iloc[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", color=ink, fontsize=9)
    ax.axvspan(holdout, periods["end"].max(), color="#52514e", alpha=0.07, lw=0)
    ax.text(holdout, 0.97, "  Hold-out", transform=ax.get_xaxis_transform(), va="top", color=muted, fontsize=9)
    ax.set_yscale("log")
    ticks = [0.5, 1, 2, 4, 8]
    ax.set_yticks(ticks, [f"{t:g}×" for t in ticks])
    ax.minorticks_off()
    ax.grid(axis="y", color="#e1e0d9", lw=0.8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#c3c2b7")
    ax.tick_params(colors=muted, length=0)
    ax.set_title("Growth of 1 PLN, net of costs (log scale)", loc="left", color=ink, fontsize=12)
    ax.legend(frameon=False, loc="upper left", labelcolor=ink, fontsize=9)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "backtest" / "readme_growth.png")
    plt.close(fig)


if __name__ == "__main__":
    growth_chart(app_data())
