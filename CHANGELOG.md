# Journal des modifications

## 2.0.0

Réécriture complète. L'application tient désormais dans `app/main.py` ; l'ancien fichier
`src/app/_main_.py` reste dans l'historique git.

### Corrigé

- Le jeu de test était remis dans l'entraînement avant le prétraitement.
- La validation finale réentraînait les modèles sur le jeu de test au lieu de les noter.
- La décomposition biais-variance mesurait la dispersion entre lignes, pas entre modèles.
- Les métriques de régression étaient affichées avec le signe inversé.
- Toutes les matrices de confusion étaient celles du dernier modèle.
- Les catégories étaient renumérotées séparément dans l'entraînement et le test à l'imputation.
- `subsample` était sans effet dans LightGBM.
- Les fichiers `.xlsx` étaient lus comme du CSV.
- Les tests de dérive n'étaient pas corrigés pour leur nombre.
- Plantages : régression logistique, forêt aléatoire en classification, Box-Cox, imputation
  paramétrique, prétraitement sans filtre de redondance, enregistrement des modèles.

### Ajouté

- Domaine non supervisé : groupes, ACP, t-SNE, anomalies.
- Validation croisée imbriquée, découpages par groupe et par date, intervalles de confiance,
  comparaison à une prédiction constante.
- Calibration, choix du seuil, SHAP par variable d'origine, validation adverse.
- Rapport HTML, script Python et configuration JSON, chacun par un bouton.
- Commande `nova`, tests, intégration continue.

### Retiré

- LIME, remplacé par SHAP pour tous les modèles.
- L'imputation par tirage dans une loi ajustée, qui rendait les prédictions aléatoires.
- L'enregistrement des modèles dans un dossier du serveur, remplacé par un téléchargement.
