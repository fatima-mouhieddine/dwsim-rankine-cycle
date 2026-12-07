# Cycle de Rankine OTEC à l'ammoniac (NH₃) — Reproduction DWSIM en Python

Application web interactive (**Streamlit**) reproduisant une simulation **DWSIM** (modèle thermodynamique **Peng-Robinson**) d'une centrale **OTEC** (*Ocean Thermal Energy Conversion*) fonctionnant avec un cycle de Rankine à l'ammoniac pur entre l'eau de surface (25 °C) et l'eau profonde (5 °C).

## Architecture du projet

- `thermo.py` — Cœur de calcul thermodynamique indépendant de Streamlit (`CoolProp` avec backend `PR` ou `HEOS`), calcul des courants, bilans énergétiques, pincements, débit minimal d'eau profonde et données de référence DWSIM.
- `pfd.py` — Génération dynamique du schéma de procédé (PFD) en SVG vectoriel.
- `app.py` — Interface web Streamlit en français (barre latérale paramétrable + 6 onglets interactifs).
- `test_thermo.py` — Tests `pytest` validant la concordance avec DWSIM, la fermeture du bilan et la gestion des erreurs.
- `requirements.txt` — Dépendances Python requises.

## Installation et lancement

Prérequis : **Python 3.10+**

1. Installer les dépendances :
   ```bash
   pip install -r requirements.txt
   ```

2. Lancer les tests de validation :
   ```bash
   pytest -v
   ```

3. Démarrer l'application web :
   ```bash
   streamlit run app.py
   ```

## Description des onglets (aperçu de l'interface)

- **Barre latérale** : sélection du modèle (`Peng-Robinson (comme DWSIM)` ou `Référence (HEOS)`), 3 corrections optionnelles avec info-bulles (A : translation de volume NH₃, B : eau en Peng-Robinson, C : eau profonde 50/50 NH₃-H₂O), paramètres modifiables par équipement avec unités et bornes, et bouton **Réinitialiser aux valeurs du professeur**.
- **Bandeau supérieur** : métriques clés (P1, puissance turbine E1, puissance nette, chaleurs échangées, débit minimal d'eau profonde pure pour le pincement cible) et alertes automatiques en cas d'anomalie (courant 2 non diphasique, violation du second principe / pincement négatif).
- **Onglet 1 — Schéma de procédé** : PFD SVG interactif affichant les équipements (`HX-2`, `R-1`, `X-1`, `HX-3`, `PUMP-1`), les courants ammoniac (`1`, `2`, `3`, `4`, `1A`) avec `T (°C)`, `P (atm)` et fraction vapeur `x`, les courants d'eau (`SURFACE WATER IN/OUT`, `DEPTH WATER IN/OUT`) et les flux d'énergie (`E1`, `E4`).
- **Onglet 2 — Résultats par étape** : fiches détaillées pour chaque équipement avec entrées, propriétés thermodynamiques des courants associés et commentaire d'analyse.
- **Onglet 3 — Tableau des courants** : tableau complet (`T` en °C et K, `P` en atm et Pa, débit en g/s et kg/s, `h`, `s`, fraction vapeur, phase) avec export **CSV**.
- **Onglet 4 — Diagramme T-s** : graphique Plotly traçant la cloche de saturation de l'ammoniac, la détente isentropique théorique `1 → 2s`, le cycle réel `1 → 2 → 3 → 4 → bulle(P1) → 1A` et les points annotés.
- **Onglet 5 — Bilans et rendement** : puissances `W_turbine`, `W_pompe`, `W_net` (en kW et kcal/h), chaleurs `Q_évap` et `Q_cond`, rendement thermique, rendement de Carnot, rapport des deux, résidu du bilan d'énergie et débit minimal d'eau profonde pure.
- **Onglet 6 — Comparaison avec DWSIM** : tableau comparatif à 4 modèles (`DWSIM`, `PR brut`, `PR corrigé`, `HEOS`) avec code couleur et écarts en **K** pour les températures et en **%** pour les autres grandeurs, accompagné de graphiques à barres Plotly.

## Comparaison des résultats : DWSIM vs Python

Le tableau ci-dessous compare les valeurs issues du fichier DWSIM (`dwsim_rankine_cycle.dwxmz`, package **Peng-Robinson**) avec les trois configurations Python (`thermo.py` / `CoolProp`) pour les paramètres par défaut (`T1 = 20 °C`, `P2 = 613 144,93 Pa`, `ṁ_NH3 = 1,0 kg/s`, `η_turbine = η_pompe = 75 %`, `ṁ_surf = 180,7715 kg/s`, `ṁ_prof = 35,3564 kg/s`). Pour les températures, l'écart est exprimé en **K** (`T_Python − T_DWSIM`), et en **%** pour les autres grandeurs.

| Grandeur                              | Unité | DWSIM      | PR brut    | Écart PR brut | PR corrigé | Écart PR corrigé | HEOS       | Écart HEOS |
| :------------------------------------ | :---: | :--------: | :--------: | :-----------: | :--------: | :--------------: | :--------: | :--------: |
| Pression haute `P1` (courant `1`)     | Pa    | 854 616,87 | 854 976,94 | +0,042 %      | 854 976,94 | +0,042 %         | 857 039,77 | +0,284 %   |
| Température sortie turbine `T2`       | K     | 283,1501   | 283,1817   | +0,032 K      | 283,1817   | +0,032 K         | 283,0724   | -0,078 K   |
| Fraction vapeur sortie turbine `x2`   | -     | 0,98468    | 0,98457    | -0,011 %      | 0,98456    | -0,012 %         | 0,98106    | -0,368 %   |
| Température sortie condenseur `T3`    | K     | 283,1501   | 283,1817   | +0,032 K      | 283,1817   | +0,032 K         | 283,0724   | -0,078 K   |
| Température sortie pompe `T4`         | K     | 283,2271   | 283,2711   | +0,044 K      | 283,2679   | +0,041 K         | 283,1543   | -0,073 K   |
| Température sortie évap. `T1A` (`A1`) | K     | 293,1500   | 293,1500   | 0,000 K       | 293,1500   | 0,000 K          | 293,1500   | 0,000 K    |
| Puissance turbine `X-1` (`E1`)        | kW    | 32,2096    | 32,2519    | +0,131 %      | 32,2178    | +0,025 %         | 31,4981    | -2,209 %   |
| Puissance pompe `PUMP-1` (`E2`/`E4`)  | kW    | 0,51675    | 0,5766     | +11,580 %     | 0,5159     | -0,156 %         | 0,5203     | +0,696 %   |
| Puissance nette `W_net`               | kW    | 31,6928    | 31,6753    | -0,055 %      | 31,7019    | +0,029 %         | 30,9778    | -2,256 %   |
| Chaleur évaporateur `HX-2` (`Q_évap`) | kW    | 1 275,5253 | 1 275,3978 | -0,010 %      | 1 275,4130 | -0,009 %         | 1 233,2906 | -3,311 %   |
| Chaleur condenseur (`HX-1`/`HX-3`)    | kW    | 1 243,8326 | 1 243,7225 | -0,009 %      | 1 243,7111 | -0,010 %         | 1 202,3128 | -3,338 %   |
| Rendement thermique `η_th`            | %     | 2,4847     | 2,4836     | -0,046 %      | 2,4856     | +0,037 %         | 2,5118     | +1,091 %   |
| Température eau de surface sortie     | K     | 296,5842   | 296,4627   | -0,122 K      | 296,5842   | 0,000 K          | 296,5184   | -0,066 K   |
| Température eau profonde sortie       | K     | 280,1933   | 286,5154   | +6,322 K      | 279,9613   | -0,232 K         | 286,2369   | +6,044 K   |
| Fraction vapeur eau profonde sortie   | -     | 0,19005    | 0,00000    | -100,000 %    | 0,19078    | +0,383 %         | 0,00000    | -100,000 % |

## Corrections appliquées

Trois corrections **optionnelles** (désactivées par défaut, activables dans la barre latérale) permettent d'expliquer et de réduire les écarts par rapport à DWSIM **sans jamais injecter de résultat DWSIM dans le calcul** :

### Correction A — Pompe `PUMP-1` (translation de volume NH₃)
- **Cause** : l'équation cubique Peng-Robinson (`PR`) brute sous-estime la densité de l'ammoniac liquide saturé à `P2` (`559,17 kg/m³` contre `624,89 kg/m³` avec `HEOS`), ce qui surestime le travail de compression liquide (`v · ΔP`) de `+11,58 %`.
- **Méthode** : activation d'une translation de volume sur l'ammoniac (`AbstractState("PR", "Ammonia")`) via `set_fluid_parameter_double(0, "c", c)`.
- **Paramètre calibré (sur `HEOS`, sans DWSIM)** : `c = 0,01703026 × (1 / ρ_PR − 1 / ρ_HEOS)` évalué au liquide saturé à `P2 = 613 144,93 Pa`, soit **`c = 3,2031 × 10⁻⁶ m³/mol`**.
- **Effet** : `W_pompe` passe de `0,5766 kW` (`+11,58 %`) à **`0,5159 kW`** (`−0,16 %` vs DWSIM `0,51675 kW`), et `W_turbine` passe de `32,2519 kW` (`+0,13 %`) à **`32,2178 kW`** (`+0,025 %` vs DWSIM `32,2096 kW`).

### Correction B — Eau de surface (`HX-2`)
- **Cause** : le code utilise par défaut l'équation de référence de l'eau (`IAPWS` / `HEOS`, `cp ≈ 4 182 J/(kg·K)`), tandis que DWSIM applique Peng-Robinson à l'eau pure (`cp ≈ 4 506 J/(kg·K)`).
- **Méthode** : option `Propriétés de l'eau : IAPWS (défaut) / Peng-Robinson (comme DWSIM)` utilisant `AbstractState("PR", "Water")` et un flash `(h, P)` en sortie.
- **Paramètre calibré** : aucun (équation d'état `PR` directe sur l'eau).
- **Effet** : la température de sortie d'eau de surface passe de `296,4627 K` (`−0,122 K`) à **`296,5842 K`** (`0,000 K` d'écart par rapport à `296,584 K` dans DWSIM).

### Correction C — Eau profonde (`HX-3`, différence de données d'entrée)
- **Cause** : dans le fichier `dwsim_rankine_cycle.dwxmz`, le courant froid d'entrée (`depth wter in`) a été saisi comme un mélange équimolaire **50 % NH₃ / 50 % H₂O** (molaire) et non comme de l'eau pure.
- **Méthode** : mode optionnel utilisant `AbstractState("PR", "Ammonia&Water")` avec `set_mole_fractions([0.5, 0.5])`, puis bilan `h_sortie = h_entrée + Q_cond / ṁ` (`ṁ = 35,3563789 kg/s`) et flash `(h, P)`.
- **Paramètre calibré** : paramètre d'interaction binaire `kij` réglé par dichotomie pour obtenir une fraction vapeur d'entrée de `0,1724` à `5 °C` et `1 atm` (`set_binary_interaction_double(0, 1, "kij", kij)`), donnant **`kij = −0,251433`**.
- **Effet** : la température de sortie passe de `286,515 K` (`+6,32 K`) à **`279,961 K`** (fraction vapeur sortie `0,1908` vs `0,1901` dans DWSIM), ne laissant qu'un écart résiduel de **`−0,232 K`** dû aux différences de règles de mélange entre CoolProp et DWSIM.
- **Remarque physique** : ce mélange `NH₃-H₂O` n'a pas de sens physique pour de l'eau pure ; le mode **eau pure** reste actif par défaut et signale le débit minimal requis d'environ **`73,36 kg/s`** pour respecter un pincement de `1 K`.

> **Écarts volontairement conservés :** les petits écarts (`< 0,15 %`) sur `P1`, `T2`, `T4`, `x2`, `Q_évap` et `Q_cond`, ainsi que l'écart `HEOS` vs DWSIM (`~3,3 %` sur les chaleurs échangées, représentatif de l'incertitude du modèle `PR`), restent visibles tels quels.
