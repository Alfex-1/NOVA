# Architecture

## Une règle

`src/nova` ne connaît pas Streamlit. `app` ne calcule rien. L'application, la commande `nova` et un
notebook donnent donc les mêmes résultats, et le moteur se teste sans interface.

```
app/views ──> nova.supervised ───┐
          ──> nova.unsupervised ─┤
nova.cli ────────────────────────┴──> nova.preprocessing, nova.transformers, nova.config
```

Les deux domaines ne s'importent pas l'un l'autre.

## Déroulé supervisé

`nova.supervised.experiment.run_experiment` se lit de haut en bas :

1. `data.prepare_dataset` nettoie les lignes et met le test de côté ;
2. `splitting.make_folds` construit les plis ;
3. `tuning.tune` optimise un modèle sur des plis internes ;
4. `evaluation.cross_validate_model` le note sur des plis externes ;
5. `evaluation.select_model` choisit ;
6. `evaluation.bootstrap_scores` note le choix sur le test.

`ExperimentResult` contient tout. Les diagnostics et l'interprétation, coûteux, sont des fonctions
séparées qui prennent ce résultat en entrée.

## Conventions

- **Configuration** : modèles Pydantic qui refusent les champs inconnus et les combinaisons absurdes.
- **Erreurs** : `NovaError` pour ce que l'utilisateur peut corriger, affichée telle quelle. Toute
  autre exception est un bug, et doit se voir.
- **Métriques** : gardées dans leur signe naturel. Seul `Metric.oriented` change le signe, pour
  comparer.
- **Tuning** : le prétraitement ne dépend pas des hyperparamètres ; il est ajusté une fois par pli,
  puis réutilisé par tous les essais.

## Ajouter

**Un modèle** : une fonction `space`, une fonction `build` et une ligne dans `_SPECS`
(`supervised/models.py`). L'application, la commande et les tests le prennent en compte.

**Une métrique** : une ligne dans `_ALL` (`supervised/metrics.py`).

**Une étape de prétraitement** : un transformateur scikit-learn dans `transformers.py`, un champ dans
`PreprocessConfig`, un branchement dans `preprocessing.py`. Ce qu'il apprend doit l'être dans `fit`.

**Une page** : un fichier dans `app/views`, déclaré dans `app/main.py`.
