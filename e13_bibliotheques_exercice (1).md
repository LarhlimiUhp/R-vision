# Exercice sur `e13_bibliotheques.py`

Module : Développement et déploiement d'applications intelligentes  
Élément du programme : 1.3 (panorama des outils : NumPy, pandas, scikit-learn, PyTorch)  
Niveau : débutant confirmé à intermédiaire. Durée : 30 minutes. Barème : 10 points, 1 point par question.

L'exercice porte sur le script `e13_bibliotheques.py`, à garder sous les yeux. Les parties A et B se font sans ordinateur. La partie C demande d'écrire quelques lignes.

## Rappel : le résultat du script

```
pandas       : (290, 2) lignes et colonnes ; {'positive': 145, 'negative': 145}
NumPy        : 10.7 mots en moyenne, 21 au plus
scikit-learn : matrice (290, 112), exactitude sur ses propres avis 0.866
joblib       : LogisticRegression rechargé
PyTorch      : étape   1, perte 0.691
PyTorch      : étape  50, perte 0.255
PyTorch      : étape 200, perte 0.211
PyTorch      : 113 paramètres appris
```

## Énoncé

### Partie A : comprendre (3 points)

1. Le script utilise cinq bibliothèques. Donnez le rôle de chacune, en une phrase, d'après ce qu'elle fait ici.
2. Que contient `y` après la ligne 20 ? Donnez son type, ses valeurs possibles et sa somme.
3. La matrice `vecteurs` a pour forme `(290, 112)`. Que représentent ces deux nombres ?

### Partie B : prévoir (3 points)

4. Le script annonce une exactitude de 0,866 « sur ses propres avis ». Peut-on dire que le modèle est juste dans 86,6 % des cas ? Que faut-il faire pour obtenir une mesure honnête ?
5. On supprime la ligne 37, `optimiseur.zero_grad()`. Python signale-t-il une erreur ? Comment la perte évolue-t-elle ?
6. Le réseau a 113 paramètres. Combien en aurait-il avec un vocabulaire de 500 colonnes ? Et avec une couche cachée de 16 neurones entre l'entrée et la sortie, pour 112 colonnes ?

### Partie C : modifier (4 points)

7. Avec NumPy, calculez sans boucle la part des avis de plus de 10 mots.
8. Avec pandas, calculez la longueur moyenne des avis de chaque classe. Les avis négatifs sont-ils plus longs ?
9. Calculez l'exactitude du réseau PyTorch sur les 290 avis. Comparez-la à celle de scikit-learn, et proposez une explication de l'écart.
10. Enregistrez les poids du réseau dans un fichier, puis rechargez-les. En quoi cette opération diffère-t-elle de `joblib.dump` et `joblib.load` ?

---

## Correction détaillée

### Question 1

**Méthode.** On associe chaque bloc du script à la bibliothèque qui y travaille.

**Réponse.**

| Bibliothèque | Ce qu'elle fait dans le script |
|---|---|
| pandas | Elle lit le fichier CSV et compte les avis de chaque classe. |
| NumPy | Elle calcule la moyenne et le maximum d'un tableau de longueurs, sans boucle. |
| scikit-learn | Elle transforme les textes en nombres, puis apprend un modèle classique. |
| joblib | Elle enregistre le modèle appris dans un fichier, puis le recharge. |
| PyTorch | Elle apprend les mêmes poids avec un réseau, en montrant la perte et le gradient. |

**À retenir.** Ces bibliothèques ne sont pas concurrentes. Elles s'enchaînent : lire, calculer, apprendre, enregistrer.

### Question 2

**Méthode.** On lit la ligne de gauche à droite, une opération à la fois.

**Réponse.**

- `avis["label"] == "negative"` compare chaque étiquette au mot « negative ». Le résultat est une colonne de `True` et de `False`.
- `.astype(int)` transforme `True` en 1 et `False` en 0.
- `.to_numpy()` sort le résultat de pandas, sous la forme d'un tableau NumPy.

`y` est donc un tableau NumPy de 290 entiers. Chaque valeur vaut 1 pour un avis négatif et 0 pour un avis positif. Sa somme vaut 145 : c'est le nombre d'avis négatifs. Les cinq premières valeurs sont `[0 0 1 1 1]`. Vérifié par exécution.

**Pourquoi cette transformation ?** Un modèle calcule sur des nombres. PyTorch, en particulier, n'accepte pas des étiquettes écrites en lettres.

**Erreur fréquente.** Croire que 1 désigne la classe positive. Ici, c'est l'inverse : la comparaison porte sur « negative ».

### Question 3

**Réponse.** 290 est le nombre d'avis : une ligne par avis. 112 est le nombre de mots différents trouvés dans l'ensemble des avis : une colonne par mot. La case d'une ligne et d'une colonne contient le poids de ce mot dans cet avis. Ce poids vaut 0 quand le mot est absent, ce qui est le cas le plus fréquent.

**Lien avec PyTorch.** Le réseau du bloc 5 reçoit ces 112 colonnes en entrée. C'est pour cela que sa couche s'écrit `torch.nn.Linear(x.shape[1], 1)`, où `x.shape[1]` vaut 112.

### Question 4

**Réponse.** Non. Le modèle est jugé sur les avis qui ont servi à l'entraîner. Cette mesure dit s'il a retenu ses exemples. Elle ne dit rien de son comportement sur un avis nouveau.

Pour une mesure honnête, on met des avis de côté avant l'entraînement :

```python
x_app, x_test, y_app, y_test = train_test_split(
    avis["review"], y, test_size=0.2, random_state=42, stratify=y)
vectoriseur = TfidfVectorizer().fit(x_app)
honnete = LogisticRegression(max_iter=1000).fit(vectoriseur.transform(x_app), y_app)
print(honnete.score(vectoriseur.transform(x_test), y_test))
```

Résultat de l'exécution : 0,879 sur les 58 avis mis de côté, soit 51 avis bien classés. Sur ses propres 232 avis, ce même modèle obtient 0,888.

**Une limite de cette mesure.** Le fichier contient des avis écrits plusieurs fois : 98 lignes sur 290 sont des doublons. Dans ce découpage, 35 des 58 avis mis de côté figurent aussi, mot pour mot, dans la partie apprentissage. La valeur 0,879 reste donc trop favorable. L'exercice complet sur ce script (`e13_bibliotheques_exercice_complet.md`) retire les doublons avant de découper : l'exactitude tombe alors à 0,769 sur 39 avis.

**Deux points à remarquer.**

- Le vectoriseur est ajusté sur la partie apprentissage seulement (`fit(x_app)`), puis appliqué à la partie test (`transform`). L'ajuster sur tous les avis ferait entrer dans le modèle une information du jeu de test.
- La valeur 0,879 est proche de 0,866, et même un peu plus haute. Cela ne rend pas la première mesure valable. Les deux nombres ne concernent pas le même modèle : l'un a appris sur 290 avis, l'autre sur 232. Et sur 58 avis, un seul avis pèse 1,7 point.

**Erreur fréquente.** Penser que le score sur ses propres exemples est toujours « un peu trop beau », et qu'il suffit de le diminuer. On ne corrige pas cette mesure : on la remplace.

### Question 5

**Réponse.** Python ne signale aucune erreur. C'est ce qui rend cet oubli dangereux.

PyTorch additionne les gradients tant qu'on ne les remet pas à zéro. Sans la ligne 37, chaque étape ajoute son gradient à ceux de toutes les étapes précédentes. Le réseau finit par se déplacer dans une direction qui n'a plus de rapport avec la perte actuelle.

Résultat de l'exécution :

| Étape | Avec `zero_grad()` | Sans `zero_grad()` |
|---|---|---|
| 1 | 0,691 | 0,691 |
| 50 | 0,255 | 0,279 |
| 200 | 0,211 | 1,310 |

La première étape est identique : il n'y a encore rien à additionner. À l'étape 50, l'écart est faible. À l'étape 200, la perte est remontée à 1,31, plus haut que la valeur de départ.

**À retenir.** L'ordre d'une étape d'apprentissage est toujours le même : calculer la perte, remettre les gradients à zéro, calculer les gradients (`backward`), mettre à jour les poids (`step`).

### Question 6

**Méthode.** Une couche `Linear(a, b)` possède $a \times b$ poids et $b$ biais.

**Réponse.**

- Le réseau actuel : `Linear(112, 1)`, soit $112 \times 1 + 1 = 113$.
- Avec 500 colonnes : `Linear(500, 1)`, soit $500 + 1 = 501$ paramètres.
- Avec une couche cachée de 16 neurones : `Linear(112, 16)` puis `Linear(16, 1)`. La première couche a $112 \times 16 + 16 = 1\,808$ paramètres. La seconde en a $16 + 1 = 17$. Total : 1 825.

Les deux résultats ont été vérifiés avec PyTorch.

**Lecture.** Une seule couche cachée multiplie le nombre de paramètres par seize. Pour 290 avis, c'est beaucoup : le réseau aurait six paramètres par exemple, et il retiendrait ses exemples au lieu d'apprendre une règle générale.

### Question 7

**Réponse.**

```python
part = (longueurs > 10).mean()
print(f"{(longueurs > 10).sum()} avis de plus de 10 mots, soit {part:.3f}")
```

- `longueurs > 10` compare tout le tableau à 10, en une instruction. Le résultat est un tableau de `True` et de `False`.
- `.sum()` compte les `True`, car `True` vaut 1 : on obtient 115.
- `.mean()` donne directement la proportion : $115 / 290 \approx 0{,}397$.

Vérifié par exécution : 115 avis, soit 39,7 %.

**Erreur fréquente.** Écrire une boucle `for` avec un compteur. Elle donne le même résultat, en quatre lignes au lieu d'une, et bien plus lentement sur un grand tableau.

### Question 8

**Réponse.**

```python
moyennes = avis.assign(mots=longueurs).groupby("label")["mots"].mean().round(2)
print(moyennes.to_dict())
```

- `assign(mots=longueurs)` ajoute une colonne `mots` au tableau, sans modifier l'original.
- `groupby("label")` regroupe les lignes par classe.
- `["mots"].mean()` calcule la moyenne de la colonne dans chaque groupe.

Résultat de l'exécution : `{'negative': 10.61, 'positive': 10.88}`.

Les avis négatifs ne sont pas plus longs : ils font 10,61 mots en moyenne, contre 10,88 pour les positifs. L'écart, 0,27 mot, est négligeable. La longueur d'un avis n'aide donc pas à deviner sa classe.

**À retenir.** Avant d'entraîner un modèle, on regarde les données avec pandas. Une idée simple, comme « les clients mécontents écrivent plus », se vérifie en une ligne.

### Question 9

**Réponse.**

```python
with torch.no_grad():
    predit = (reseau(x) > 0).float()
print((predit == cible).float().mean().item())
```

- `reseau(x)` renvoie un nombre par avis. Ce nombre est positif quand le réseau penche pour la classe 1 (négatif), ce qui correspond à une probabilité supérieure à 0,5.
- `(... > 0).float()` transforme ce nombre en prédiction, 0 ou 1.
- `predit == cible` compare aux bonnes réponses, et la moyenne donne l'exactitude.
- `torch.no_grad()` indique qu'on ne calcule pas de gradient : on mesure, on n'apprend pas.

Résultat de l'exécution : 0,883, contre 0,866 pour scikit-learn.

**Explication de l'écart.** Les deux modèles ont la même forme : un poids par mot et un biais. Mais la régression logistique de scikit-learn freine ses poids par défaut : elle applique une pénalité qui les empêche de grandir. Le réseau PyTorch n'a aucun frein. Il colle donc de plus près aux 290 avis.

Cet écart ne dit pas que le réseau est meilleur. Les deux mesures sont faites sur les avis d'entraînement : voir la question 4. Un modèle qui colle davantage à ses exemples peut être moins bon sur des avis nouveaux.

### Question 10

**Réponse.**

```python
torch.save(reseau.state_dict(), "models/e13_reseau.pt")

copie = torch.nn.Linear(112, 1)
copie.load_state_dict(torch.load("models/e13_reseau.pt"))
```

`state_dict()` renvoie les poids du réseau, sous la forme d'un dictionnaire. Le fichier ne contient que ces nombres. Vérifié par exécution : le réseau rechargé donne exactement les mêmes sorties que l'original.

**Différence avec joblib.**

| | `joblib.dump` / `joblib.load` | `torch.save(state_dict)` / `load_state_dict` |
|---|---|---|
| Ce qui est enregistré | L'objet entier : sa classe et ses poids. | Les poids seulement. |
| Pour recharger | Une ligne suffit. | Il faut d'abord recréer un réseau de la même forme. |
| En cas de forme différente | Sans objet. | Erreur immédiate. |

Vérifié : charger ces poids dans `torch.nn.Linear(100, 1)` échoue avec `Error(s) in loading state_dict for Linear`.

**À retenir.** Avec PyTorch, on livre deux choses : le fichier des poids, et le code qui décrit la forme du réseau. L'un sans l'autre ne sert à rien.

---

## Barème et fichier joint

Chaque question vaut 1 point. Pour les questions 7 à 10, la moitié du point va au code, l'autre moitié à l'explication.

Le fichier `e13_exercice_solution.py` contient le code de toutes les réponses chiffrées. Il a été exécuté sous Linux avec Python 3.13, NumPy 2.5, pandas 3.1, scikit-learn 1.10 et PyTorch 2.16 (version sans carte graphique). Il se lance depuis le dossier `code`, qui contient `data/demo_reviews.csv` et le dossier `models`.
