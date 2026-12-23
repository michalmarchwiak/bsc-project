# Ranking modeli zależności

AIC/BIC – średnie po datach (okno estymacji); Vuong – liczba dat, w których R-vine jest istotnie lepszy / gorszy (poziom 5%, poprawka Schwarza); MCS – Model Confidence Set na dziennej stracie −log-score poza próbą (α = 0.1); testy – odsetek szeregów (strategie × profile) bez odrzucenia na poziomie 0.05 w teście Kupca, Christoffersena (cc), Z₂ i Du–Escanciano; śr. ranga – średnia ranga CE portfeli modelu w każdej parze (strategia, profil) spośród 7 modeli (1 – najlepszy).

## Próba kalibracyjna

| model | śr. AIC | śr. BIC | Vuong: R-vine lepszy | Vuong: R-vine gorszy | śr. log-score/dzień | MCS log-score (p) | Kupiec | Christoffersen | Z₂ | DE | śr. ranga CE |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| cvine | -75133 | -73920 | 156 | 0 | 35.17 | nie (0.000) | 94% | 94% | 75% | 88% | 2.62 |
| empirical |  |  | 0 | 0 |  |  () | 91% | 91% | 81% | 88% | 2.75 |
| gauss | -123222 | -110479 | 156 | 0 | 39.65 | nie (0.086) | 84% | 97% | 75% | 81% | 3.88 |
| rvine | -117394 | -116078 | 0 | 0 | 58.36 | tak (1.000) | 94% | 84% | 72% | 91% | 4.50 |
| indep | 0 | 0 | 156 | 0 | 0.00 | nie (0.000) | 97% | 97% | 97% | 97% | 4.56 |
| student_t | -106100 | -93351 | 156 | 0 | 43.99 | nie (0.000) | 84% | 91% | 75% | 81% | 4.62 |
| dvine | -111357 | -110061 | 156 | 0 | 55.61 | nie (0.000) | 88% | 94% | 84% | 88% | 5.06 |

## Próba hold-out

| model | śr. AIC | śr. BIC | Vuong: R-vine lepszy | Vuong: R-vine gorszy | śr. log-score/dzień | MCS log-score (p) | Kupiec | Christoffersen | Z₂ | DE | śr. ranga CE |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| cvine | -100536 | -98974 | 70 | 0 | 40.03 | nie (0.000) | 97% | 97% | 97% | 97% | 1.38 |
| indep | 0 | 0 | 70 | 0 | 0.00 | nie (0.000) | 97% | 97% | 97% | 97% | 3.12 |
| rvine | -179555 | -177980 | 0 | 0 | 75.98 | tak (1.000) | 97% | 97% | 97% | 97% | 3.94 |
| empirical |  |  | 0 | 0 |  |  () | 97% | 97% | 97% | 97% | 4.72 |
| dvine | -170889 | -169355 | 70 | 0 | 72.26 | nie (0.000) | 97% | 97% | 97% | 97% | 4.78 |
| gauss | -188537 | -172283 | 48 | 1 | 73.88 | nie (0.002) | 97% | 97% | 97% | 97% | 4.81 |
| student_t | -124815 | -108556 | 70 | 0 | 43.09 | nie (0.000) | 97% | 97% | 97% | 97% | 5.25 |

