# Méthodologie

Ce document explique les choix statistiques de NOVA, et ce qu'ils ne permettent pas de conclure.

## Supervisé

### 1. Séparer d'abord, apprendre ensuite

Les doublons sont retirés, puis le jeu de test est mis de côté avant tout calcul. Ensuite, chaque
étape qui apprend quelque chose des données (médiane d'imputation, bornes des valeurs extrêmes,
moyenne et écart-type, modalités rares, encodage par la cible, choix des variables redondantes,
axes d'ACP) est dans un `Pipeline` scikit-learn. Dans une validation croisée, elle est donc
réapprise dans chaque pli, sur sa seule partie entraînement.

Le découpage suit la structure des données :

| Données | Découpage |
|---|---|
| Lignes indépendantes, régression | aléatoire |
| Lignes indépendantes, classification | stratifié sur la cible |
| Plusieurs lignes par client, patient… | par groupes entiers |
| Lignes datées | le passé pour entraîner, le plus récent pour tester |

NOVA ne peut pas deviner qu'un fichier contient plusieurs lignes par client. C'est à vous de
l'indiquer ; sans cela, le score est trop optimiste.

### 2. Optimiser sans se mentir

Optuna explore les hyperparamètres (échantillonneur TPE, arrêt précoce des essais médiocres). Le
premier essai utilise des réglages usuels : l'optimisation ne peut pas faire pire.

Le meilleur score trouvé pendant l'optimisation est un maximum, donc optimiste. La **validation
croisée imbriquée** corrige ce biais : l'optimisation est refaite dans chaque pli externe, et le
modèle est noté sur des lignes qu'elle n'a pas vues. Elle multiplie le coût par le nombre de plis ;
NOVA la propose par défaut sous 20 000 lignes. Au-delà, le jeu de test est assez grand pour donner
à lui seul une estimation précise.

### 3. Comparer avec honnêteté

Les scores de plis différents ne sont pas indépendants : les plis partagent leurs données
d'entraînement. L'erreur standard habituelle est trop petite, et le test de Student usuel trouve
des différences qui n'existent pas. NOVA utilise la correction de **Nadeau et Bengio (2003)**, et
ajuste les p-values par **Holm**.

Limites : la correction est une approximation, et le modèle de référence a été choisi sur ces mêmes
scores. Ces p-values aident à voir que deux modèles se valent, pas à prouver qu'un modèle est
supérieur. Pour des plis temporels, elles sont encore plus approximatives.

La règle « le plus simple, à une erreur standard près » choisit le modèle le plus simple parmi ceux
que les données ne départagent pas.

### 4. Noter une seule fois

Seul le modèle retenu est noté sur le test. Voir tous les modèles sur le test inviterait à choisir
d'après lui, ce qui le transformerait en jeu de validation. Les intervalles viennent d'un bootstrap
qui rééchantillonne l'unité indépendante : la ligne, le groupe, ou un bloc de lignes consécutives.
Ils mesurent l'incertitude due à la taille du test, pas celle due à l'entraînement.

Relancer dix expériences en regardant chaque fois le score de test revient au même que choisir
d'après le test. Aucun logiciel ne peut vous en empêcher.

Le modèle exporté est par défaut réentraîné sur toutes les données, avec les mêmes hyperparamètres.
Le test évalue cette procédure ; lui donner plus de données de même nature ne la dégrade
généralement pas.

### 5. Diagnostics

- **Biais et variance.** Le modèle est réentraîné sur des échantillons bootstrap, et la dispersion
  est mesurée *entre ces modèles*, pour une même ligne. En régression, erreur = biais² (bruit
  compris) + variance. En classification, décomposition de **Domingos (2000)** pour la perte 0-1.
- **Seuil de décision.** Étudié sur les prédictions hors pli, jamais sur le test.
- **Dérive.** Kolmogorov-Smirnov ou khi-deux, corrigés par **Benjamini-Hochberg**, doublés du PSI :
  sur un gros fichier, un écart infime est significatif. La validation adverse complète ces tests
  variable par variable. Ces outils détectent un écart ; ils ne disent pas s'il nuit au modèle.
- **Importance par permutation.** Calculée sur la variable brute. Deux variables corrélées se
  partagent l'importance.
- **SHAP.** Contributions regroupées par variable d'origine. Elles décrivent le modèle, pas les
  causes.

### Choix par défaut discutables

- **Imputation par la médiane avec indicateur d'absence.** Simple et robuste pour prédire. Tirer au
  hasard dans une loi ajustée, comme le faisait la première version, ajoute du bruit et rend les
  prédictions instables.
- **Valeurs extrêmes laissées telles quelles.** Les borner est une décision métier.
- **Log loss en classification.** Elle juge les probabilités, sans dépendre d'un seuil.
- **Pas de rééquilibrage des classes.** Il déforme les probabilités ; déplacer le seuil suffit en
  général.
- **Transformer la cible** par un logarithme fait prédire plutôt la médiane que la moyenne : les
  totaux prédits sont alors sous-estimés.

## Non supervisé

### Groupes

Un algorithme de clustering trouve toujours des groupes, même dans du bruit. NOVA pose trois
questions au découpage retenu :

1. **Les groupes sont-ils séparés ?** Silhouette. Une ligne classée comme bruit compte pour zéro,
   sinon HDBSCAN gagnerait en écartant les lignes difficiles.
2. **Sont-ils stables ?** Accord (indice de Rand ajusté) entre découpages de deux sous-échantillons.
3. **Fait-on mieux que le hasard ?** Chaque colonne est mélangée indépendamment, ce qui détruit les
   liens entre variables, et la recherche est refaite. La p-value est la part de mélanges qui font
   aussi bien.

Limites : le test porte sur les *relations entre variables*. Des groupes dus à une seule variable
bimodale survivent au mélange et ne seront pas jugés significatifs. Il est aussi appliqué au
découpage déjà choisi comme le meilleur, ce qui le rend un peu optimiste. Enfin, la silhouette
favorise les groupes compacts et ronds.

Les groupes ne sont jamais comparés par des tests sur les variables qui ont servi à les construire :
la p-value serait minuscule par construction.

### Dimensions

Le nombre d'axes d'ACP est choisi par **analyse parallèle (Horn, 1965)** : un axe est retenu si sa
valeur propre dépasse ce que donnent des données sans aucun lien. t-SNE est proposé comme image, pas
comme preuve.

### Anomalies

Moyenne des rangs d'Isolation Forest et de Local Outlier Factor. La proportion de lignes signalées
est votre choix, jamais une estimation. Aucune ligne n'est supprimée.

## Gros fichiers

| Étape | Lignes utilisées |
|---|---|
| Essais d'optimisation | 50 000 par pli (30 000 au-delà de 20 000 lignes) |
| Entraînement et score final | toutes |
| Recherche de groupes | 10 000, puis extension par plus proche voisin |
| Stabilité, silhouette | 2 000 et 3 000 |
| SHAP | 300 (50 pour KNN) |

Les données tiennent en mémoire vive. Au-delà, échantillonnez avant d'importer : passé quelques
centaines de milliers de lignes, le gain de précision est souvent faible.

## Références

- Benjamini, Hochberg (1995). *Controlling the False Discovery Rate.*
- Bergsma (2013). *A bias-correction for Cramér's V and Tschuprow's T.*
- Domingos (2000). *A Unified Bias-Variance Decomposition.*
- Horn (1965). *A rationale and test for the number of factors in factor analysis.*
- Nadeau, Bengio (2003). *Inference for the Generalization Error.*
- Varma, Simon (2006). *Bias in error estimation when using cross-validation for model selection.*
