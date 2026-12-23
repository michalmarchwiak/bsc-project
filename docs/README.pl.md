# bsc-project – ryzyko i alokacja funduszu z uwzględnieniem zależności aktywów

Projekt bada, czy jawne modelowanie zależności między aktywami (kopuły winorośli i kopuły
eliptyczne) poprawia alokację wielosegmentowego funduszu dla inwestorów o różnej awersji do ryzyka.
Fundusz składa się z 10 sub-funduszy: ok. 80 instrumentów z GPW i giełd USA w każdej dacie (SF1–SF9; spółki
wybierane punktowo w czasie z puli ok. 260 instrumentów) oraz 8 rodzin obligacji oszczędnościowych Skarbu
Państwa (SF10). Wszystkie wyniki są liczone w PLN, ze stopą wolną od ryzyka WIBOR 1M.

Pakiet `pf` (`src/pf`) obejmuje:

- marginesy AR(1)–GJR-GARCH(1,1) ze skośnym rozkładem t Hansena oraz margines deterministyczny
  dla obligacji oszczędnościowych (stopa znana ex ante);
- 7 modeli zależności: R-, C- i D-vine, kopuły Gaussa, t, niezależności i empiryczną;
- miesięczne scenariusze stóp zwrotu z adaptacyjną liczbą symulacji;
- prognozy VaR/ES z osobnego generatora: bootstrap blokowy dziennych reszt warunkowany stanem stresu
  i reżimem zmienności;
- dwupoziomową optymalizację składu według ekwiwalentu pewności CRRA z karą za zależność w dolnym
  ogonie, dla 5 profili inwestora;
- backtest kroczący 2008–2026 z próbą hold-out;
- testy wsteczne VaR/ES, MC ex post oraz ranking strategii i modeli.

Szczegóły metody i wzory: [`docs/backtest.md`](backtest.md),
[`docs/dependence_model.md`](dependence_model.md) i [`docs/savings_bonds.md`](savings_bonds.md) (SF10).

## Najważniejsze wyniki

**Zakres.** Wyniki, poza tabelą prognoz ryzyka, pochodzą z przebiegu bieżącej konfiguracji (`run_id` = `dd3f6223383c`, 22–23 grudnia 2026).
Wcześniejszy przebieg `7d0ff370e76f` zawierał błędne scenariusze kopuł Gaussa i t: w 92 i 74 z 226 dat zawyżały one ES
portfeli kontrolnych (głównie SF5) o ponad 30%, najwyżej 4,5 raza. W bieżącym przebiegu odchylenia tych kopuł nie
przekraczają 25%. Przyczyny błędu nie ustalono, a po ponownym przeliczeniu nie wystąpił.

226 dat rebalansowania 2008-01 – 2026-10, kalibracja 156 miesięcy, hold-out 69 miesięcy (2021-01 – 2026-09),
232 szeregi bazowe. Stopy są miesięczne, netto po kosztach 0,1% wartości transakcji. Ekwiwalent pewności (CE) liczono
od stóp nadwyżkowych nad WIBOR 1M, w skali rocznej, przy γ danego profilu.

CE [% rocznie]: hold-out, w nawiasie kalibracja.

| profil | `ce_dep`* | `ce`* | `ce_dep_ov`* | `maxret_es`* | `min_es`* | `ew` | `mv_hist` | `idx_spx` | `idx_wig20` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| P1 (γ = 10) | 2,36 (1,14) | 2,20 (0,44) | – | 1,40 (−0,47) | 1,33 (0,28) | 3,08 (0,81) | 2,57 (0,78) | 2,49 (−1,22) | −9,54 (−25,59) |
| P2 (γ = 7) | 3,78 (3,03) | 4,40 (2,26) | – | 2,77 (1,55) | 1,88 (1,26) | 4,09 (2,50) | 4,25 (1,73) | 5,20 (2,54) | −1,94 (−17,76) |
| P3 (γ = 5) | 5,24 (4,24) | 6,34 (4,07) | 5,38 (4,86) | 4,11 (3,10) | 2,36 (1,65) | 4,77 (3,64) | 5,61 (3,59) | 7,03 (5,03) | 2,99 (−12,83) |
| P4 (γ = 3) | 4,65 (8,70) | 6,08 (8,82) | 4,73 (9,09) | 6,10 (4,28) | 2,61 (1,84) | 5,45 (4,80) | 8,43 (5,58) | 8,88 (7,50) | 7,81 (−8,04) |
| P5 (γ = 1,5) | 11,37 (14,95) | 11,48 (15,80) | 11,38 (14,73) | 8,23 (5,61) | 2,89 (2,06) | 5,96 (5,69) | 11,42 (5,92) | 10,28 (9,36) | 11,35 (−4,49) |

\* Średnia po 7 modelach zależności. Warianty `_ov` (nakładka opcyjna, polityka P3) liczono dla profili P3–P5.
Strategia główna R-vine × `ce_dep`: 2,49 / 3,80 / 5,39 / 3,47 / 10,90 w hold-out (P1–P5).

- **Istotność:** przewaga strategii nie jest istotna statystycznie. W hold-out test Ledoita–Wolfa nie odrzuca równości
  wskaźnika Sharpe'a z `ew` dla strategii głównej w żadnym profilu (p = 0,27–0,90). Z 224 szeregów modelowych istotnie
  różni się 8: to wyłącznie `min_es_ov` i każdy z nich jest gorszy od `ew`. Model Confidence Set obejmuje 27 i 28
  z 32 szeregów w P1–P2 oraz 53–56 z 60 w P3–P5, w tym strategię główną w każdym profilu.
- **CE vs benchmarki:** w hold-out średnie `ce_dep` nie wygrywa ze wszystkimi benchmarkami w żadnym profilu, a `ce` tylko
  w P5, o 0,06 p.p. W P1 najlepsze są równe wagi, a w P2–P4 S&P 500. W kalibracji `ce_dep` wygrywa w P1, P2, P4 i P5,
  a w P3 przegrywa z `idx_spx`.
- **Kara za zależność:** `ce_dep` ma wyższy CE niż `ce` w P1 w obu próbach, w P2–P3 tylko w kalibracji, a w P4–P5 niższy
  w obu. Na siatce κ (kalibracja) najlepsze jest κ = 2 dla P1–P3, κ = 0,05 dla P4 i κ = 0 dla P5.
- **Koncentracja:** `ce_dep` trzyma w hold-out średnio 7,3 (P1) do 2,4 (P5) sub-funduszy, a SF1 i SF2 mają łącznie
  38% (P1) do 86% (P5) wagi. Limit `w_max` wiąże w P1–P3 w niemal każdej dacie, a w P4–P5 w mniej niż 2% dat.
- **Nakładka opcyjna:** po ograniczeniu mnożnika (`m_cap`) różnica CE wobec wariantów bazowych `ce`, `ce_dep`
  i `maxret_es` wynosi w hold-out od 0,0 do +0,9 p.p., a w kalibracji od −0,2 do +1,2 p.p. Pominięcie 2020-09
  i 2021-01 nie zmienia tego obrazu. `min_es_ov` ma w P4–P5 ujemny CE.
- **Modele zależności:** R-vine ma najniższe średnie BIC i jako jedyny należy do MCS według log-score w obu próbach,
  ale średnia ranga CE jego portfeli jest dopiero czwarta w kalibracji i trzecia w hold-out. Najlepszą w obu próbach ma
  C-vine, choć dopasowuje się wyraźnie gorzej i zaniża ryzyko SF8 (ES ok. połowy wartości z R-vine). W hold-out druga
  jest kopuła niezależności, czyli model bez zależności.
- **Prognozy ryzyka:** odsetek przekroczeń VaR 97,5% (szeregi modelowe, nominalnie 2,5%) i odsetek szeregów
  bez odrzucenia w teście Kupca (`replay_option_risk`: na razie wagi przebiegu `7d0ff370e76f`, przeliczenie na
  wagach `dd3f6223383c` trwa; 10 000 scenariuszy na datę; kolumna
  „scenariusze alokacyjne” to VaR ze scenariuszy, na których model wybierał wagi):

  | próba | scenariusze alokacyjne | bloki | bloki + reżim | Kupiec (bloki + reżim) |
  |---|---:|---:|---:|---:|
  | kalibracja | 9,27% | 4,68% | 4,70% | 92% |
  | hold-out | 8,86% | 3,57% | 2,91% | 97% |

  Reżim zmienności przyjęto po wglądzie w hold-out, więc jego wynik w tej próbie jest optymistyczny.
  Tabela: [`risk-replay-10000/summary.csv`](../artifacts/reports/risk-replay-10000/summary.csv).

Pełne tabele: [`backtest_summary.md`](../artifacts/reports/backtest_summary.md),
[`ranking_holdout.md`](../artifacts/reports/ranking_holdout.md),
[`ranking_calibration.md`](../artifacts/reports/ranking_calibration.md),
[`dependence_models.md`](../artifacts/reports/dependence_models.md),
[`es_mc.md`](../artifacts/reports/es_mc.md); wykresy w [`figures/backtest/`](../figures/backtest/).
Sekcja 9 w [`backtest.md`](backtest.md) opisuje jeszcze przebieg `83254f06e339`.

## Uniwersum i dane

`config/subfunds.yaml` definiuje dwa uniwersa (klucz `universe` albo zmienna `PF_UNIVERSE`):

- **`pit` (domyślne)** – skład SF1, SF2, SF9 i spółek wydobywczych w SF8 jest wybierany punktowo w czasie z szerszej
  puli spółek (ok. 40 spółek GPW, ok. 120 dużych spółek USA, 36 REIT-ów, 18 spółek wydobywczych). W dacie t do SF
  wchodzi 10 spółek (SF8: 5 spółek obok 5 ETF-ów na złoto) o największej wartości obrotu z 12 miesięcy przed
  ostatnią rewizją styczniową, spośród spółek z historią ≥ 750 sesji. Reguła używa tylko danych sprzed t
  (`pf.universe`, opis: [`docs/backtest.md`](backtest.md)). Modele daty obejmują ok. 80 aktywów składu.
- **`fixed`** – pierwotna stała lista z tabeli poniżej, dobrana z perspektywy 2026 r. (obciążenie doborem ex post);
  zachowana do porównań.

Benchmarki rynkowe (`market_benchmarks` w `config/backtest.yaml`): S&P 500 z dywidendami (ETF SPY w PLN) i WIG20TR.

| SF | segment | tickery (uniwersum `fixed`) |
|---|---|---|
| SF1 | akcje polskie | PKO, PZU, KGH, PKN, PEO, LPP, CDR, DNP, PGE, CPS (GPW) |
| SF2 | akcje USA | AAPL, MSFT, NVDA, AMZN, GOOGL, JPM, JNJ, XOM, PG, WMT |
| SF3 | rynki rozwinięte ex-USA | EFA, EWJ, EWU, EWG, EWQ, EWL, EWC, EWA, EWN, EWS |
| SF4 | rynki wschodzące | EEM, MCHI, INDA, EWZ, EWW, EWT, THD, IDX, TUR, EZA |
| SF5 | obligacje skarbowe USA | SHY, IEI, IEF, TLT, GOVT, VGSH, VGIT, VGLT, SCHO, SCHR |
| SF6 | obligacje korporacyjne IG | LQD, VCIT, VCSH, IGSB, IGIB, USIG |
| SF7 | obligacje high yield | HYG, JNK, ANGL, FALN |
| SF8 | złoto i spółki wydobywcze | GLD, IAU, SGOL, GDX, GDXJ, NEM, AEM, KGC, WPM, FNV |
| SF9 | nieruchomości (REIT) | PLD, AMT, EQIX, O, SPG, PSA, WELL, DLR, EXR (AVB niedostępny) |
| SF10 | obligacje oszczędnościowe Skarbu Państwa | OTS, DOS, DOR, ROR, TOZ, TOS, COI, EDO (`*.SP`) |

**Notowania.** Dzienne notowania z okresu 2005-01-04 – 2026-10-29 pochodzą z Yahoo Finance, a jako
źródło zapasowe służy Stooq. Ceny w USD są przeliczane na PLN po średnim kursie NBP. Dni bez obrotu
(zerowy wolumen) są pomijane. Wynik: dzienne log-stopy `data/processed/log_returns_pln.csv`.

**Obligacje oszczędnościowe (SF10).** Nie są notowane, więc ich stopy wynikają z warunków emisji ze zbioru
obrotomierz.pl „Obligacje oszczędnościowe Skarbu Państwa: emisje i oprocentowanie” (Błażewski 2026,
[10.5281/zenodo.23208023](https://doi.org/10.5281/zenodo.23208023), CC BY 4.0; dane MF i listy emisyjne).
Indeks rodziny to wartość pozycji (nominał + narosłe odsetki) kupionej w 2005 r. lub przy debiucie
rodziny i rolowanej przy wykupie po cenie zamiany (`pf.data.savings_bonds`). Kupony są reinwestowane.
Sprzedaż przed wykupem obciąża opłata za wcześniejszy wykup z listu emisyjnego. Stopa w horyzoncie miesiąca
jest znana ex ante, więc SF10 ma margines deterministyczny i nie wchodzi do kopuł. Indeksy DOS i TOZ kończą
się po wycofaniu tych rodzin ze sprzedaży (2023-01, 2024-05). ROS i ROD (tylko „Rodzina 800+”) pominięto.
Szczegóły: [`docs/savings_bonds.md`](savings_bonds.md).

**Brak AVB.** AvalonBay wycofano z obrotu w 2026 r. i jego historia nie jest już dostępna w Yahoo
ani w Nasdaq.

**Stopa wolna od ryzyka.** Docelowo dzienny WIBOR 1M (Stooq). Ponieważ ten był niedostępny, użyto
średniej miesięcznej WIBOR 1M z Eurostatu, a dla 10.2026 stopy referencyjnej NBP. Wynik:
`artifacts/market/riskfree_pln.parquet`.

**Skład sub-funduszy w czasie.** Instrumenty notowane krócej niż 750 sesji w oknie nie wchodzą do
optymalizacji. Sub-fundusz bez takiego instrumentu ma wagę 0: SF7 do 2010-05, SF1 do 2008-02.
Obligacje SF10 wymagają 21 sesji w oknie i notowania w sesji t−1 (OTS od 2017-11, ROR i DOR od 2022-07,
TOS od 2022-09; DOS do 2023-01, TOZ do 2024-05).

## Metoda w skrócie

1. **Marginesy.** Dla każdego instrumentu AR(1)–GJR-GARCH(1,1) ze skośnym rozkładem t, w oknie
   1260 sesji przed datą decyzji. Panel standaryzowanych reszt jest przekształcany w
   pseudo-obserwacje z rang. Obligacje SF10 mają margines deterministyczny: dzienna stopa w horyzoncie
   to średnia z 21 ostatnich sesji, bez innowacji. Nie wchodzą do panelu reszt ani do kopuł.
2. **Modele zależności.** Siedem kopuł estymowanych na tych samych pseudo-obserwacjach: rangach sum reszt
   z k = 5 kolejnych sesji (`dependence.aggregation`; k = 1 – panel dzienny). Sumy ograniczają wpływ
   asynchroniczności zamknięć GPW i NYSE oraz fixingu NBP na zależność w horyzoncie miesiąca. Winorośle
   mają obcięcie na 3 drzewach i sekwencyjną MNW par z rodzin Gauss/t/Clayton/Gumbel (z obrotami)
   i Frank, z wyborem rodziny według AIC. Ocena: AIC/BIC, test Vuonga i log-score poza próbą.
3. **Scenariusze ex ante.** 21-dniowe ścieżki GARCH z kopuły z adaptacyjną liczbą N: symulacja
   kończy się, gdy błąd standardowy ES jest ≤ 2% jego wartości. Wszystkie modele korzystają ze
   wspólnych liczb losowych.
4. **Optymalizacja dla każdego profilu** (P1–P5 różnią się γ, κ i limitami):

   max CE_γ(w) − κ·σ^EW·wᵀΛ(q)w,

   gdzie CE_γ to ekwiwalent pewności CRRA na scenariuszach, a Λ(q) to macierz zależności w dolnym
   ogonie. Optymalizacja ma dwa poziomy: najpierw wagi tickerów w sub-funduszu, potem wagi
   sub-funduszy. Obowiązują limity wagi tickera w SF, wagi SF i ekspozycji look-through.
   Stała stopa SF10 w scenariuszach daje Λ_ij(q) = 0, więc SF10 nie zwiększa kary za zależność.
   Porównywane strategie: `ce_dep`, `ce` (κ = 0), `maxret_es`, `min_es` oraz benchmarki `ew`
   i `mv_hist` (shrinkage Ledoita–Wolfa).
5. **Backtest.** Rebalansowanie co miesiąc. Decyzja zapada w pierwszej sesji miesiąca na danych do
   dnia poprzedniego, a transakcja na jej zamknięciu. Między datami portfel jest trzymany z dryfem
   wag. Koszt: 0,1% wartości transakcji oraz, przy sprzedaży obligacji SF10, opłata za wcześniejszy
   wykup. Analizę wrażliwości (opóźnienie 0, q = 0,10, ρ_S, siatka κ) liczono tylko na kalibracji.
   Parametry zamrożono przed hold-out.
6. **Prognozy VaR/ES.** Scenariusze z kroku 3 służą tylko do wyboru wag. Prognozy ryzyka wszystkich
   portfeli (strategie każdego modelu, `ew`, `mv_hist`, warianty `_ov` z wypłatami opcji) liczy jeden
   generator: N = 10 000 ścieżek z bloków 5 kolejnych wierszy dziennego panelu pseudo-obserwacji,
   przepuszczonych przez kwantyl skośnego t i rekursję GARCH. Pierwszy blok zaczyna się po sesji o tym
   samym stanie stresu co ostatnia sesja okna (stres: średnia standaryzowanych reszt w dolnym kwantylu 20%).
   Gdy 21-sesyjna zmienność średniej stopy jest w górnym kwintylu okna, każdy kolejny blok z
   prawdopodobieństwem 1/2 zaczyna się po sesji o wysokiej zmienności. Kolumna `forecast_model` ma
   wartość `empirical_daily_regime`. Różnice trafności VaR między modelami zależności wynikają więc tylko
   ze składu portfeli.
7. **Ocena.** Testy Kupca, Christoffersena, Acerbiego–Szekely (Z₂) i Du–Escanciano. MC ex post: FHS,
   bootstrap stacjonarny i wielowymiarowe MC. Ranking: CE, Sharpe z SE Lo, Sortino, Calmar, Omega,
   STARR, MCS i test Ledoita–Wolfa różnicy Sharpe'a.

## Struktura repozytorium

```
config/            parametry (YAML): models, backtest, profiles, subfunds, savings_bonds, options
data/              dane surowe (raw/) i przetworzone (processed/); data_import.py, data_manipulation.py
src/pf/
  data/            pobieranie danych, stopa wolna od ryzyka (riskfree), kontrola kompletności (quality),
                   indeksy obligacji oszczędnościowych SF10 (savings_bonds)
  models/          marginesy GARCH, kopuły parowe, R-vine, interfejs modeli zależności, ocena (gof)
  sim/             scenariusze (adaptacyjne N, wspólne liczby losowe)
  opt/             CE i gradient (utility), kara za zależność, profile i optymalizacja dwupoziomowa,
                   LP Rockafellara–Uryaseva (cvar), średnia–wariancja z Ledoitem–Wolfem (mv)
  universe.py      skład sub-funduszy punktowo w czasie (wybór spółek z puli według obrotów)
  backtest/        daty i okna (data), krok daty (engine), realizacja stóp (realized), testy VaR/ES,
                   miary, MC ex post, ranking
  options/         moduł opcji (wycena, IV, powierzchnia zmienności, PPUT) i miesięczna nakładka opcyjna
                   na tickery SF (rejestr, σ_imp, NAV, polityki P0–P3, warianty SFk_OV, walidacja BXM/PPUT)
pipelines/         skrypty uruchomieniowe (python -m pipelines.<nazwa>)
artifacts/         wyniki: backtest/<run_id>/ (tabele), reports/ (raporty .md), market/, models/
figures/           wykresy (log_returns/, backtest/)
docs/              dokumentacja metodologii
tests/             testy jednostkowe i integracyjne (bez sieci)
```

## Instalacja i testy

```bash
pip install -e ".[dev]"
pytest -q              # ok. 300 testów bez dostępu do sieci (ok. 2 min)
pytest -m network      # testy sieciowe (źródła danych)
```

CI (`.github/workflows/ci.yml`) uruchamia `pytest -q` dla każdego pusha i PR.

## Pełne wyniki (poza Gitem)

W repozytorium są tylko raporty, wykresy backtestu, dane wejściowe i małe tabele aplikacji (`artifacts/app/`). Pełne
tabele przebiegów są w GitHub Releases:

```bash
python -m pipelines.results_archive fetch   # pobiera archiwum i sprawdza SHA-256
python -m pipelines.results_archive pack    # nowe archiwum: dist/bsc-results.zip
python -m pipelines.publish_summary         # odświeża artifacts/app/ i wykres w README
```

Wykresy tickerów i zmienność kroczącą odtwarzają `data_manipulation.py` i `volatility_estimators.py`.

## Uruchomienie

Pipeline'y uruchamia się z katalogu repozytorium w podanej kolejności. Instalacja pakietu (`pip install -e .`) nie jest
wymagana: przy jej braku `pipelines/__init__.py` dopisuje `src/` do ścieżki importu. Są przyrostowe i wznawialne: policzone daty i modele
są pomijane.

```bash
# 1. Dane (sieć): notowania, kursy NBP, obligacje oszczędnościowe, log-stopy w PLN, obroty, stopa wolna od ryzyka
python data_import.py --missing-only   # tylko tickery bez pliku w data/raw/ohlcv (bez flagi: wszystkie od nowa)
python data_manipulation.py --no-plots # tabele stóp i data/processed/turnover_monthly.csv (bez flagi: także wykresy)
python -m pf.data.riskfree
# WIG20TR (benchmark) pochodzi ze Stooq; gdy pobranie się nie uda: zapisz CSV jako data/raw/stooq/wig20tr.csv

# 2. Modele zależności na próbie kalibracyjnej (ok. 3 min) → artifacts/reports/dependence_models_full_sample.md
python -m pipelines.fit_rvine_full_sample --jobs 4

# 3. (opcjonalnie) pomiar kosztu i prognoza czasu backtestu → artifacts/reports/scenario_timing.md
python -m pipelines.scenario_timing --jobs 3
#    (opcjonalnie) dobór agregacji panelu reszt: zależność stóp 21-dniowych w scenariuszach a w danych
python -m pipelines.dependence_diagnostics --jobs 4      # → artifacts/reports/dependence_diagnostics.md

# 4. Nakładka opcyjna (ok. 45 min) – pozycje opcyjne wymagane przez backtest (config/backtest.yaml: options_overlay)
python -m pipelines.options_monthly --jobs 4

# 5. Backtest (ok. 45 h CPU z wariantami _ov; na 4 rdzeniach ok. 11,5–19 h): kalibracja, zamrożenie parametrów, hold-out
python -m pipelines.backtest --sample calibration --jobs 4
python -m pipelines.backtest --sample holdout --jobs 4
python -m pipelines.backtest --consolidate-only

# 6. MC ex post (ok. 10 min) i ranking z raportami i wykresami (ok. 1 min)
python -m pipelines.expost_mc --jobs 4
python -m pipelines.ranking
```

Pojedyncze daty: `python -m pipelines.backtest --dates 2008-10-01 --no-consolidate`.

Porównanie metod prognoz VaR/ES na zapisanych wagach (bez ponownej alokacji; domyślnie przebieg `dd3f6223383c`,
wynik w `risk-replay/forecasts.csv` i `summary.csv`):

```bash
python -m pipelines.replay_option_risk --sample all --scenarios 10000 --jobs 4 --output artifacts/reports/risk-replay-10000
```
Przebieg na pierwotnej liście spółek: poprzedź każde polecenie z kroków 2–6 zmienną `PF_UNIVERSE=fixed`
(osobny `run_id`). Panel dzienny: `dependence.aggregation.days: 1` w `config/models.yaml`.

Starszy pipeline `python -m pipelines.monthly_rebalance` (skład sub-funduszy na danych 2011–2020,
wyniki w `artifacts/rebalance/`) pozostaje bez zmian.

## Wyniki i artefakty

| plik | zawartość |
|---|---|
| `artifacts/reports/backtest_summary.md` | podsumowanie przebiegu, najlepsze szeregi, testy VaR/ES, wrażliwość |
| `artifacts/reports/ranking_{calibration,holdout}.md` | ranking strategii per profil (CE, Sharpe, MCS, p-wartości testów) |
| `artifacts/reports/dependence_models.md` | ranking modeli zależności (AIC/BIC, Vuong, log-score, testy) |
| `artifacts/reports/es_mc.md` | VaR/ES ex post (FHS, bootstrap, MC wielowymiarowe) vs ex ante i historyczne |
| `artifacts/reports/risk-replay-10000/` | prognozy VaR/ES trzech metod na zapisanych wagach i podsumowanie (przekroczenia, strata kwantylowa, FZ0) |
| `artifacts/reports/weights/` | wagi tickerów strategii głównej w czasie (CSV, opis w README) |
| `artifacts/backtest/<run_id>/periods.parquet` | miesięczne stopy brutto/netto, koszty, obrót, r_f każdego szeregu |
| `artifacts/backtest/<run_id>/weights_tickers.parquet` | wagi tickerów, SF i look-through wszystkich 230 szeregów bazowych |
| `artifacts/backtest/<run_id>/forecasts.parquet` | prognozy ex ante (VaR, ES, E[R], CE) z realizacją i PIT; `hit_with_loss` / `hit_with_profit` – przekroczenia przy stracie / dodatniej stopie |
| `artifacts/backtest/<run_id>/tests.parquet` | testy Kupca, Christoffersena, Z₂, Du–Escanciano |
| `artifacts/backtest/<run_id>/universe.parquet` | skład uniwersum `pit` w każdej dacie (ranking obrotów, wybór spółek) |
| `figures/backtest/` | majątek i obsunięcia, skład W w czasie, krocząca Sharpe, ES vs straty |

Szereg identyfikuje czwórka `model | strategia | profil | wariant`, np. `rvine|ce_dep|P3|base`.
Benchmarki mają model `-`. Benchmarki rynkowe `idx_spx` i `idx_wig20` nie mają wag ani prognoz ex ante.

## Odtwarzalność

- **Identyfikator przebiegu.** `run_id` to skrót SHA-256 konfiguracji i pliku danych. Zmiana
  parametrów tworzy nowy katalog `artifacts/backtest/<run_id>/`.
- **Ziarna losowe.** Zależą od daty (wspólne W dla modeli) oraz od daty i modelu.
- **Pamięć podręczna.** Modele z danej daty są zapisywane w `artifacts/backtest/cache/` pod
  skrótem danych okna, więc dopisanie nowych sesji nie wymusza ponownej estymacji wcześniejszych dat.
- **Manifest.** `artifacts/manifest.json` przechowuje skróty plików, wersje pakietów i parametry.
- **Parametry hold-out.** Zamrożone parametry meta zapisuje `frozen_params.json`.
- **Pliki poza repozytorium.** Pełne wyniki są w GitHub Releases. Pliki pośrednie (`dates/`, `tails/`, stopy dzienne)
  odtwarza ponowne uruchomienie pipeline'u.

## Ograniczenia

- **Asynchroniczność.** Notowania GPW i NYSE oraz fixing NBP nie są synchroniczne, przez co dzienna zależność
  jest zniekształcona. Kopuły na sumach 5-dniowych reszt ograniczają ten efekt, ale go nie usuwają.
- **Uniwersum.** Pule spółek w uniwersum `pit` obejmują tylko spółki notowane do dziś, a ranking opiera się na
  wartości obrotu (przybliżenie wielkości spółki), więc obciążenie przeżywalnością jest ograniczone, nie usunięte.
- **Heurystyka dwupoziomowa.** Dekompozycja optymalizuje CE pojedynczego SF z γ inwestora, więc nie
  daje optimum łącznego.
- **Oczekiwane stopy.** Pochodzą ze stałych AR(1) w oknie i są obarczone dużym błędem.
- **Winsoryzacja innowacji.** Symulowane innowacje są ograniczone do 2·max|ε̂| z okna, co zapobiega
  eksplozji rekursji GARCH przy rozkładach z η < 4.
- **Krótki hold-out.** 69 miesięcy i niska moc testów miesięcznych utrudniają rozstrzygnięcia.
- **Prognozy ryzyka.** Wariant z reżimem zmienności wybrano po wglądzie w hold-out; w kalibracji nie różni się
  od bloków bez reżimu. Próg 0,80 i prawdopodobieństwo 1/2 są stałymi w kodzie (`pf.sim.scenarios`), a nie
  parametrami konfiguracji. Przy ujemnym VaR (np. `min_es_ov`) przekroczenie może oznaczać dodatnią stopę.
  Kolumny `exp_return` i `ce_exante` w `forecasts.parquet` pochodzą z generatora prognoz, nie z modelu alokacji.
- **Limity koncentracji.** W P4–P5 limit `w_max` nie wiąże. Wagę SF ogranicza iloraz c_LT / maxᵢ w_{k,i},
  więc profile agresywne trzymają 2–3 sub-fundusze, głównie SF1 i SF2. W P1–P3 `w_max` (0,20–0,25) wiąże
  z założenia. Wartości te wskazał przybliżony wariant kontrfaktyczny na przebiegu `3ababedef5d8`, w którym
  hold-out był już znany, więc ocena w hold-out ma charakter opisowy.
- **Nakładka opcyjna.** Mnożnik m_t = VIX/σ̂_SPX jest zaszumiony i bez ograniczenia sięga 2,5. Ograniczenie
  `m_cap` (kwantyl 95% historii m_s z okna estymacji) obniża go w 19 z 226 dat, najwyżej do 1,67. Premie
  tickerów proxy pozostają modelowe.
- **Indeksy obligacji SF10.** Odzwierciedlają rolowaną pozycję jednego rocznika, a nie serię bieżącą,
  którą kupuje inwestor w dniu t. Prognoza stopy z 21 sesji pomija zmianę stopy w nowym okresie odsetkowym.

Pełna lista: [`docs/backtest.md`](backtest.md), sekcja 11.

## Moduł opcji

Osobny moduł (`src/pf/options`, `docs/options_module.md`) obejmuje dane zmienności (indeksy Cboe),
zrzuty łańcuchów opcji, wycenę Blacka–Scholesa–Mertona, zmienność implikowaną, parametryczną
powierzchnię zmienności i replikację strategii PPUT. Dane rynkowe są odświeżane codziennie przez
`.github/workflows/refresh.yml`. Kalibracja i walidacja:
`python -m pipelines.calibrate_surface`, `python -m pipelines.validate_pput`.

### Miesięczna nakładka opcyjna

`pipelines.options_monthly` wycenia w każdej dacie rebalansowania hipotetyczne opcje europejskie bliskie ATM
(K/S ∈ {0,95; …; 1,05}, |ln(K/F)| ≤ 0,06) na każdy ticker SF1–SF9. Opcje są rozliczane w kolejnej dacie
i włączane do NAV sub-funduszu według polityki: P0 (brak), P1 (stały put lub covered call), P2 (reguły na
cenie ubezpieczenia m_t, trendzie i reżimie zmienności) albo P3 (LP max E[R] − λ·CVaR na scenariuszach
GARCH-kopuła). σ_imp jest odtwarzana modelowo (GVZ dla ETF-ów na złoto, w pozostałych przypadkach
σ̂_GARCH × m_t, m_t = VIX/σ̂_SPX z górnym ograniczeniem `m_cap`), bo dla większości tickerów nie ma notowanych
opcji miesięcznych. Warianty SFk_OV wchodzą
jako kolumny poziomu 2 optymalizacji profili ≥ P3. Wycena jest walidowana replikacją Cboe BXM i PPUT.

```bash
python -m pipelines.options_monthly --jobs 4     # rejestr, polityki, NAV, portfele, walidacja, raport
```

Główny backtest uwzględnia nakładkę przy każdej reewaluacji (sekcja `options_overlay` w `config/backtest.yaml`):
dla profili ≥ P3 każda strategia ma bliźniaka `<strategia>_ov` z kolumnami SFk_OV na poziomie 2, a kurs USD/PLN
jest aktywem modelu. Wyniki: `artifacts/options/`, `artifacts/subfunds_overlay_nav.parquet`,
`artifacts/reports/options_monthly_backtest.md`, `artifacts/reports/options_validation.md`.
Metoda i ograniczenia: [`docs/options_monthly.md`](options_monthly.md).

Wnioski z wcześniejszego przebiegu `3ababedef5d8` (przed `m_cap`):

- **Polityka P3 to niemal pełne zabezpieczenie.** Przy λ = 2 nakładka jest collarem w 89–100% miesięcy,
  ze sprzedanym callem ATM o h = 1 dla 78% par (ticker, data). SFk_OV traci ekspozycję na aktywo bazowe: SF1_OV
  ma zwrot −0,05% i zmienność 1,2% rocznie przy koszcie κ ok. 3,7% rocznie, czyli mniej niż WIBOR 1M.
  SFk_OV w USD zachowują głównie ekspozycję na kurs USD/PLN.
- **Wycena zawyża premie sprzedawanych opcji.** Przy `atm_adj = 1` replika BXM wyprzedza indeks Cboe
  o 5,4 p.p. rocznie, a przy `atm_adj` = 0,775 (estymata z kwotowań SPY) o −0,7 p.p. Backtest używa `atm_adj = 1`.
- **Przewaga wariantów `_ov` nie jest odporna.** Kolumny SFk_OV mają średnio 2–8% wagi w strategiach CE,
  a różnica CE skupia się w 2020-09 i 2021-01 (m_t ≈ 2,5). `min_es_ov` trzyma ok. 50% w SF1_OV i ma CE ujemny.
- **Zmiana po przebiegu:** m_t ma górne ograniczenie `implied_vol.m_cap` w `config/options.yaml`: kwantyl 95%
  historii m_s z okna estymacji marginesu S&P 500 (dane ≤ t − 1). Na datach backtestu wiąże w 19 z 226 dat,
  a w 2020-09 i 2021-01 obniża m_t z ok. 2,5 do 1,54 i 1,67.
- **Pozostałe zalecenia przed użyciem wyników `_ov`:** `atm_adj` ≈ 0,8 i β ≈ −0,5 oraz niższe λ (0,1–0,25),
  przy którym decyzje są zróżnicowane.

