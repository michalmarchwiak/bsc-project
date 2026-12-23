# Backtest – podsumowanie

Przebieg `dd3f6223383c`; daty rebalansowania 2008-01-02 – 2026-10-01 (226), w tym okresy realizacji: kalibracja 156 mies., hold-out 69 mies. Opóźnienie wykonania 1 sesja, koszt 0.1% wartości transakcji, r_f – WIBOR 1M.
Szeregi bazowe: 232 (7 modeli × 4 strategie × 5 profili + 7 modeli × 4 strategie × 3 profile z nakładką opcyjną `_ov` + ew + idx_spx + idx_wig20 + 5 × mv_hist).
Scenariusze: mediana N = 12500, maks. 50000; odsetek par (data, model) z N = n_max: 0.2%.
Czas: średnio 1186 s/datę (1 proces), łącznie 74.4 h CPU.
Luzowanie c_LT: 0.00% problemów poziomu 2; W_max: 0.00%; maxret_es bez rozwiązania przy ES ≤ ES(EW) (min ES): 0.00%.

## Najlepsze szeregi wg CE – próba kalibracyjna

| profil | 1. | 2. | 3. | ew (CE) | rvine/ce_dep (CE, miejsce) | w MCS |
|---|---|---|---|---:|---|---:|
| P1 | cvine/ce_dep (2.65) | empirical/ce_dep (2.31) | empirical/ce (2.04) | 0.81 | 1.69 (7.) | 32 |
| P2 | cvine/ce_dep (4.30) | empirical/ce_dep (3.90) | gauss/ce_dep (3.53) | 2.50 | 3.04 (6.) | 31 |
| P3 | rvine/ce_ov (5.89) | cvine/ce_ov (5.36) | cvine/ce_dep_ov (5.33) | 3.64 | 4.19 (24.) | 60 |
| P4 | cvine/ce_ov (11.30) | cvine/ce (11.03) | cvine/ce_dep_ov (10.86) | 4.80 | 8.28 (23.) | 47 |
| P5 | cvine/ce (17.42) | cvine/ce_ov (17.08) | cvine/ce_dep (16.65) | 5.69 | 14.00 (26.) | 39 |

## Najlepsze szeregi wg CE – próba hold-out

| profil | 1. | 2. | 3. | ew (CE) | rvine/ce_dep (CE, miejsce) | w MCS |
|---|---|---|---|---:|---|---:|
| P1 | cvine/ce (4.10) | ew (3.08) | cvine/min_es (3.08) | 3.08 | 2.49 (9.) | 27 |
| P2 | cvine/ce (6.14) | idx_spx (5.20) | indep/ce (4.80) | 4.09 | 3.80 (14.) | 28 |
| P3 | empirical/ce_ov (7.76) | cvine/ce (7.30) | student_t/ce_ov (7.30) | 4.77 | 5.39 (21.) | 56 |
| P4 | cvine/maxret_es_ov (9.18) | idx_spx (8.88) | indep/ce (8.61) | 5.45 | 3.47 (42.) | 56 |
| P5 | cvine/ce_ov (12.61) | cvine/ce (12.61) | cvine/ce_dep (12.38) | 5.96 | 10.90 (23.) | 53 |

## Testy VaR/ES (szeregi modelowe, odsetek bez odrzucenia na poziomie 5%)

| próba | T (mies.) | oczekiwane przekr. | śr. przekr. | Kupiec | Christoffersen cc | Z₂ | DE uc | DE cc(5) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| kalibracyjna | 156 | 3.9 | 7.6 | 90% | 92% | 80% | 88% | 57% |
| hold-out | 69 | 1.7 | 2.0 | 97% | 97% | 97% | 97% | 65% |

Przy próbie miesięcznej oczekiwana liczba przekroczeń jest mała, więc moc testów jest niska.

## Wrażliwość (próba kalibracyjna, strategia ce_dep)

CE zrealizowany [% rocznie] przy γ profilu; wartości średnie po 7 modelach zależności (kolumna base – parametry wyjściowe).

| profil | base | lag0 | q10 | rhoS |
|---|---:|---:|---:|---:|
| P1 | 1.14 | 2.26 | 1.19 | 1.23 |
| P2 | 3.03 | 3.82 | 3.14 | 3.02 |
| P3 | 4.24 | 4.90 | 4.33 | 4.51 |
| P4 | 8.70 | 9.17 | 8.70 | 8.72 |
| P5 | 14.95 | 15.61 | 15.00 | 14.86 |

Siatka κ (CE [% rocznie], średnia po modelach) i wybór κ maksymalizujący Σ CE przy ograniczeniu κ_P1 ≥ … ≥ κ_P5 (informacyjnie – hold-out liczony z κ wyjściowymi):

| profil | κ = 0 | κ = 0.05 | κ = 0.15 | κ = 0.35 | κ = 0.6 | κ = 1 | κ = 2 | κ wyjściowe | κ wybrane |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| P1 | 0.44 | 0.57 | 0.65 | 0.80 | 1.00 | 1.14 | 1.39 | 1 | 2 |
| P2 | 2.26 | 2.34 | 2.44 | 2.68 | 3.03 | 3.14 | 3.34 | 0.6 | 2 |
| P3 | 4.07 | 4.10 | 4.08 | 4.24 | 4.57 | 4.69 | 4.88 | 0.35 | 2 |
| P4 | 8.82 | 8.91 | 8.70 | 8.37 | 8.11 | 7.91 | 6.83 | 0.15 | 0.05 |
| P5 | 15.80 | 14.95 | 14.17 | 13.49 | 12.70 | 11.51 | 8.13 | 0.05 | 0 |

Szczegóły: `ranking_calibration.md`, `ranking_holdout.md`, `dependence_models.md`, `es_mc.md`; wykresy: `figures/backtest/`.

