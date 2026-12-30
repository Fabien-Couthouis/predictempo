# Backlog PredicTempo (V2.1+)

Ce fichier recense les évolutions fonctionnelles et techniques prévues après la sortie de la **V2.0.0**.

---

## 1. Prédiction complète Bleu / Blanc / Rouge (Jours Blancs Tempo) — V2.1

Actuellement, la V2.0 prédit uniquement la probabilité d'un **Jour Rouge** (`P(Jour Rouge)`) sur les jours ouvrés d'hiver (novembre à mars).

### Objectif
Distinguer explicitement les trois couleurs Tempo (**Bleu**, **Blanc**, **Rouge**) sur `J+1..J+5`, en s'appuyant sur le modèle physique V2 (`peak_residual_load_mw`) et le tableau officiel RTE des seuils Blancs déjà présent dans [tableauseuils_tempoblanc_2627.xlsx](data/raw/rte/tableauseuils_tempoblanc_2627.xlsx) (stock combiné Blanc + Rouge = 65 jours).

### Travaux prévus
- **Dataset & modèle ONNX** :
  - Élargir l'entraînement et la validation croisée aux **samedis** et aux **intersaisons** (septembre–octobre, avril–mai) où les Jours Blancs sont éligibles (seuls les dimanches et jours fériés étant exclus par les règles RTE).
  - Calibrer l'incertitude `sigma_mw_by_horizon` hors cœur d'hiver.
- **État de saison (`redDaysRetriever.tsx`)** :
  - Suivre en plus le compteur cumulé **Blancs + Rouges** consommés depuis le 1er septembre (ou 1er novembre selon la règle RTE).
- **Moteur de décision (`tempoDecisionEngine.ts`)** :
  - Intégrer les seuils Blancs (`seuil_blanc_ajuste`) et étendre la simulation AR(1) Monte Carlo à 3 états (`Bleu`, `Blanc`, `Rouge`) avec mise à jour conjointe des stocks Rouge (`22`) et Blanc+Rouge (`65`).
  - Exposer `P(Bleu)`, `P(Blanc)` et `P(Rouge)` pour chaque horizon `J+1..J+5`.
- **UI mobile (`red_days_prediction.tsx`)** :
  - Afficher directement la couleur prédite (**Bleu**, **Blanc**, **Rouge**) avec ventilation des probabilités au tap.

---

## 2. Signaux PP J-2 à midi — V2.1+

- Interroger l'endpoint RTE *Signaux PP* à `J-2` après 12h00 pour affiner `J+2` lorsqu'un signal préliminaire est publié.
