# Backlog PredicTempo (V2.1+)

Ce fichier recense les évolutions fonctionnelles et techniques prévues après la sortie de la **V2.0.0**.

---

## 1. Prédiction complète Bleu / Blanc / Rouge (Jours Blancs Tempo) — V2.1 ✅ Terminé

Implémenté dans `v2-white-blue-days-prediction` : modèle dédié `lgbm_mean_residual_load_6h6h_v2.onnx` (6h–6h + rayonnement solaire + capacité PV), seuils linéaires blancs RTE 2026–2027 (`A=92100`, `B=225`, `C=375`, quotas `43`/`65`, *Vidage*), simulateur Monte Carlo bivarié AR(1) à 3 états parité Python/TypeScript, suivi `seasonWhiteDaysCount`, et UI `PredicTempo` 4 états avec barre proportionnelle 3 couleurs au tap.

---

## 2. Signaux PP J-2 à midi — V2.1+

- Interroger l'endpoint RTE *Signaux PP* à `J-2` après 12h00 pour affiner `J+2` lorsqu'un signal préliminaire est publié.
