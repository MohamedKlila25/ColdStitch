# ColdStitch : prévision de demande pour nouveaux produits de mode

Prévoir les 8 premières semaines de vente d'un article **sans historique**, à partir de sa photo et de sa fiche
produit, malgré des ventes **faussées par les ruptures de stock**, puis en déduire un **plan de démarque**.

## Résultats sur données réelles

Données H&M, segment Divided : 8 456 lancements, dont 993 testés sur trois périodes. Moyenne des trois périodes ;
wSMAPE entre 0 et 2, plus bas est meilleur.

| Modèle | wSMAPE article | wSMAPE article-semaine | Biais |
|---|---|---|---|
| Courbe moyenne de la famille | 0,719 | 0,889 | +22 % |
| Produits frères seuls | 0,750 | 0,933 | +33 % |
| XGBoost, attributs seuls | 0,663 | 0,840 | +14 % |
| XGBoost + texte | 0,667 | 0,842 | +12 % |
| **XGBoost + image** | **0,642** | **0,825** | **+9 %** |
| XGBoost + texte + image | 0,658 | 0,841 | +10 % |

- **L'image aide peut-être un peu** : 3 % d'erreur en moins par article, dans le même sens sur les trois périodes, mais
  l'intervalle à 95 % touche zéro. **Aucun gain détecté avec le texte** par rapport aux attributs structurés.
- **Les produits frères seuls font moins bien que la moyenne de la famille.**

Effet de la correction des ruptures (simulées, environ 29 % de la demande perdue), avec le modèle texte + image :

| Entraîné sur | wSMAPE article | Biais |
|---|---|---|
| Ventes brutes | 0,715 | -28 % |
| Correction par ratio | 0,680 | -19 % |
| Correction EM | 0,658 | +10 % |
| Vraie demande (idéal) | 0,656 | -2 % |

- La correction EM rapproche l'erreur de l'idéal, mais elle **surcorrige** : sur les semaines en rupture, elle surestime
  la demande de 40 à 46 %, contre une sous-estimation de 76 à 77 % sans correction.
- **Élasticité-prix** : -1,73 (erreur type 0,10), contre -0,12 avec une régression simple. La vraie valeur est inconnue.
- **Plan de démarque** : +3,0 % de valeur et -42 % de stock restant, *selon le modèle* et avec un stock simulé.

Écarts de wSMAPE article, avec intervalle à 95 % (bootstrap apparié sur les articles, négatif = meilleur) :

| Comparaison | Écart | Intervalle |
|---|---|---|
| Image, contre attributs seuls | -0,021 | [-0,041 ; 0,000] |
| Texte, contre attributs seuls | +0,004 | [-0,018 ; +0,026] |
| Texte + image, contre attributs seuls | -0,004 | [-0,028 ; +0,020] |
| **Correction EM, contre ventes brutes** | **-0,056** | **[-0,082 ; -0,030]** |
| Correction EM, contre correction par ratio | -0,021 | [-0,042 ; +0,001] |
| Correction EM, contre vraie demande | +0,002 | [-0,011 ; +0,016] |

Le gain solide est donc celui de la **correction des ruptures** face aux ventes brutes : environ 8 % d'erreur en moins.

## Démarche

| Problème | Approche | Code |
|---|---|---|
| Pas d'historique au lancement | Embeddings FashionCLIP (texte et image), puis « produits frères » : articles proches dont la courbe était déjà connue à la date de décision | `embeddings.py`, `twins.py` |
| Une vente nulle peut cacher une rupture | Demande contrefactuelle par modèle Gamma-Poisson avec exposition, estimé par EM | `censoring.py` |
| Prévision de la courbe de lancement | XGBoost Poisson enrichi du niveau, de la vitesse et de l'accélération des courbes des produits frères | `model.py` |
| Mesure utile au métier | wSMAPE et biais, par article-semaine, article et famille-semaine | `metrics.py` |
| Les démarques visent les produits qui ralentissent | Élasticité-prix par double machine learning, avec moment orthogonal compatible avec les ventes nulles | `markdown.py` |
| Budget de démarque partagé | Choix d'une trajectoire de remise par article sous contraintes de stock et de budget (relaxation lagrangienne, avec borne d'optimalité) | `markdown.py` |

## Protocole d'évaluation

- **Trois dates de décision** (septembre 2019, décembre 2019, mai 2020). À chacune, le modèle prévoit les lancements des
  28 jours suivants avec les seules informations disponibles ce jour-là. Un test automatique modifie les ventes futures
  et vérifie que les prévisions ne changent pas.
- **Ablation** : courbe moyenne de la famille, produits frères seuls, attributs seuls, puis ajout du texte, de l'image,
  et des deux.
- **Effet du débiaisage** : le même modèle est entraîné sur les ventes brutes, sur une correction par simple ratio, sur
  la correction EM et sur la vraie demande.

## Limites

- Un seul segment et une seule graine aléatoire. Les intervalles couvrent le choix des articles testés, pas la
  variabilité de l'entraînement ni celle des ruptures simulées.
- Les photos viennent d'une archive 224x224 très compressée. Sur 529 articles, 66 % des 20 plus proches voisins sont les
  mêmes qu'avec les photos officielles : l'apport de l'image peut être sous-estimé.
- La période de mai 2020 est perturbée par le Covid.
- H&M ne publie pas ses stocks. Les ventes sont prises comme vraie demande et les **ruptures sont simulées**. Le vrai
  effet des ruptures H&M n'est donc pas mesuré.
- Le prix observé est un prix moyen payé, qui mélange démarques et remises individuelles.
- Le gain du plan de démarque est **calculé par le modèle**, avec un stock simulé. Seul un test A/B le confirmerait.
- L'élasticité est supposée constante et commune à tous les articles.

## Utilisation

```bash
uv venv && uv pip install -e ".[vlm,dev]"
# Accepter les règles : kaggle.com/competitions/h-and-m-personalized-fashion-recommendations
# Placer articles.csv et transactions_train.csv dans data/raw
uv pip install kaggle && python -m coldstitch.fetch_images   # photos, dans data/mirror
coldstitch --config config.yaml      # résultats dans reports/results.json
pytest                                   # -m "not vlm" pour ne pas charger l'encodeur
```
