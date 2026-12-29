# Exercice complet : du script `e13_bibliotheques.py` à un service utilisable

Module : Développement et déploiement d'applications intelligentes  
Partie : Développement (chapitres 1 et 2)  
Niveau : débutant confirmé à intermédiaire. Durée : 2 heures. Barème : 20 points.

## Ce que l'exercice fait travailler

| Étape | Ce que vous faites | Scripts du support à relire |
|---|---|---|
| 1. Diagnostiquer | Montrer pourquoi le fichier produit par le script ne peut pas être mis en service | `e13_bibliotheques.py` |
| 2. Réécrire | Refaire l'entraînement en fonctions, avec une mesure honnête et une livraison complète | `e14_cycle.py` |
| 3. Exposer | Servir le modèle par une API | `e24_api_modele.py` |
| 4. Montrer | Construire la page qui appelle l'API | `e25_page.py` |
| 5. Vérifier et livrer | Écrire les tests, fixer les dépendances, décider quoi versionner | `test_e25_page.py`, `e27_verifier_chaine.py` |

## La situation

Une collègue du service client veut trier automatiquement les avis reçus. Elle a lancé `e13_bibliotheques.py`, elle a vu « exactitude 0.866 », et elle a trouvé le fichier `models/e13_classique.joblib`. Elle vous demande de « brancher ce fichier derrière une API ».

Votre travail tient en deux temps. Vous montrez d'abord que ce fichier ne peut pas être mis en service tel quel. Vous construisez ensuite la version qui peut l'être.

## Organisation

Tout se lance depuis le dossier `code` du support de la Partie A. Ce dossier contient déjà `data/demo_reviews.csv` et `models/`. Vous créez un sous-dossier `e13_service` avec cinq fichiers :

```
code/
  data/demo_reviews.csv
  models/
  e13_bibliotheques.py
  e13_service/
    entrainer.py
    api.py
    page.py
    test_service.py
    requirements.txt
```

---

## Énoncé

### Partie 1 : diagnostiquer le script (5 points)

**Question 1 (2 points).** Lancez `e13_bibliotheques.py`, puis, dans un interpréteur Python, rechargez `models/e13_classique.joblib` et demandez une prédiction pour l'avis « Colis arrivé cassé ». Que se passe-t-il ? Quelle ligne du script en est la cause ? Peut-on corriger le problème en ajoutant seulement un second `joblib.dump` à la fin du script ?

**Question 2 (1 point).** Affichez l'attribut `classes_` du modèle rechargé. Quelle information a été perdue, et à quelle ligne ?

**Question 3 (2 points).** Avec pandas, comptez les lignes du fichier qui répètent un avis déjà présent. Expliquez pourquoi ces répétitions faussent la mesure d'un modèle, même quand on met des avis de côté.

### Partie 2 : réécrire l'entraînement (5 points)

**Question 4 (3 points).** Écrivez `e13_service/entrainer.py`. Il contient cinq fonctions, puis un bloc principal qui les enchaîne :

| Fonction | Ce qu'elle fait |
|---|---|
| `charger()` | Lit le fichier CSV et retire les avis répétés |
| `decouper(avis)` | Met de côté 20 % des avis, avec `random_state=42` et la même proportion de classes |
| `entrainer(textes, etiquettes)` | Apprend un objet unique qui contient le vectoriseur et le modèle |
| `mesurer(chaine, textes, etiquettes)` | Renvoie un dictionnaire : nombre d'avis, exactitude, F1 macro |
| `livrer(chaine, mesures)` | Écrit `models/e13_service.joblib` et une fiche `models/e13_service.json` |

Gardez les réglages du script d'origine : `TfidfVectorizer()` et `LogisticRegression(max_iter=1000)`. La fiche contient la date, le seuil de décision (0,60) et les mesures.

**Question 5 (1 point).** Lancez `python e13_service/entrainer.py`. Comparez l'exactitude obtenue à celle du script d'origine (0,866). Laquelle annoncez-vous à votre collègue, et avec quelle réserve ?

**Question 6 (1 point).** Le script d'origine entraîne aussi un réseau PyTorch. Faut-il le livrer à la place du modèle scikit-learn ? Appuyez-vous sur les mesures suivantes, relevées sur les mêmes 39 avis mis de côté et sur le disque de la machine.

| | scikit-learn | PyTorch |
|---|---|---|
| Exactitude sur ses avis d'apprentissage | 0,837 | 0,837 |
| Exactitude sur les 39 avis mis de côté | 0,769 | 0,744 |
| Place occupée sur le disque | 164 Mo, avec NumPy et SciPy dont elle dépend | 827 Mo pour PyTorch seul |

### Partie 3 : exposer le modèle par une API (5 points)

**Question 7 (2 points).** Écrivez `e13_service/api.py` avec FastAPI :

- le modèle et sa fiche sont chargés une seule fois, au démarrage ;
- `GET /health` répond `{"status": "ok", "modele_charge": true}` (ou `false` si le fichier manque) ;
- `POST /v1/predict` reçoit `{"text": "..."}`, avec un texte de 1 à 2 000 caractères ;
- la réponse contient `label` (`POSITIVE`, `NEGATIVE` ou `INDETERMINE`), `score`, `mots` et `modele` (la date de la fiche) ;
- le verdict est `INDETERMINE` quand la probabilité la plus haute est sous le seuil de la fiche ;
- sans modèle, la route répond 503.

**Question 8 (2 points).** Écrivez la fonction `mots_decisifs(chaine, texte, vers_classe_1, combien=3)`. Elle renvoie les mots de l'avis qui ont le plus poussé vers le verdict, trois au plus. Utilisez NumPy, sans boucle sur le vocabulaire.

Indication : la contribution d'un mot est le produit de son poids TF-IDF dans l'avis par son coefficient dans le modèle. Un coefficient positif pousse vers `classes_[1]`.

**Question 9 (1 point).** L'API répond ceci pour l'avis « Produit correct mais livraison en retard » :

```json
{"label": "POSITIVE", "score": 0.632, "mots": ["livraison", "en", "mais"], "modele": "2026-12-29"}
```

Le verdict vous semble-t-il juste ? Que révèlent les trois mots affichés ?

### Partie 4 : montrer le résultat dans une page (2 points)

**Question 10 (2 points).** Écrivez `e13_service/page.py` avec Streamlit. La page contient une zone de saisie, un bouton « Analyser » désactivé tant que la zone est vide, et un tableau des avis déjà analysés. Trois cas doivent se distinguer à l'écran :

- verdict net : un message de succès, suivi des mots qui ont pesé ;
- verdict `INDETERMINE` : un avertissement qui demande une lecture humaine ;
- API arrêtée ou demande refusée : un message d'erreur, sans plantage de la page.

### Partie 5 : vérifier et livrer (3 points)

**Question 11 (2 points).** Écrivez `e13_service/test_service.py`. Les tests couvrent au moins quatre cas : le modèle livré accepte du texte ; un texte vide est refusé avec le code 422 ; l'API sans modèle répond 503 ; la page affiche un avertissement, et pas un succès, pour un verdict `INDETERMINE`.

**Question 12 (1 point).** Écrivez `requirements.txt`. PyTorch doit-il y figurer ? Parmi les fichiers suivants, lesquels versionnez-vous avec Git : le code, `data/demo_reviews.csv`, `models/e13_service.joblib`, `models/e13_service.json`, le dossier `.venv` ?

---

## Correction détaillée

### Question 1

**Méthode.** On reproduit la demande de la collègue : recharger le fichier, puis lui donner un avis écrit en français.

```python
import joblib
modele = joblib.load("models/e13_classique.joblib")
modele.predict(["Colis arrivé cassé"])
```

**Résultat de l'exécution.**

```
ValueError: Expected 2D array, got 1D array instead:
array=['Colis arrivé cassé'].
```

**Explication.** Le modèle a appris sur une matrice de 290 lignes et 112 colonnes de nombres. Il attend donc des nombres, rangés en 112 colonnes. On lui donne une phrase. La transformation du texte en nombres est faite par le vectoriseur, et le vectoriseur n'est pas dans le fichier.

La ligne 26 est en cause : `joblib.dump(classique, ...)` n'enregistre que la régression logistique.

**Peut-on ajouter un second `joblib.dump` ?** Non, pas sans modifier une autre ligne. Regardez la ligne 19 :

```python
vecteurs = TfidfVectorizer().fit_transform(avis["review"])
```

Le vectoriseur est créé, utilisé, puis abandonné : aucune variable ne le garde. Seule la matrice `vecteurs` est conservée. Il n'y a donc plus rien à enregistrer.

**Erreur fréquente.** Recréer un `TfidfVectorizer()` neuf dans l'API. Il n'aurait pas le même vocabulaire, ni les mêmes poids. Les colonnes ne correspondraient plus à celles que le modèle a apprises.

**À retenir.** Ce qui a servi à préparer les données pendant l'apprentissage doit être livré avec le modèle. La solution est un objet unique : la chaîne (Pipeline) de la question 4.

### Question 2

**Résultat de l'exécution.** `modele.classes_` vaut `[0 1]`.

**Explication.** La ligne 20 transforme les étiquettes en nombres :

```python
y = (avis["label"] == "negative").astype(int).to_numpy()
```

Le modèle a donc appris à répondre 0 ou 1. Il répondra 0 ou 1 en service. Rien, dans le fichier enregistré, ne dit que 1 veut dire « négatif ». Cette convention n'existe que dans la ligne 20 du script.

**Conséquence.** Une personne qui écrit l'API six mois plus tard doit deviner. Si elle suppose que 1 veut dire « positif », tous les verdicts sont inversés, et aucun message d'erreur ne le signale.

**À retenir.** scikit-learn accepte des étiquettes écrites en lettres. En les gardant, le modèle livré répond `negative` ou `positive`, et `classes_` vaut `['negative', 'positive']`. La conversion en 0 et 1 n'était nécessaire que pour PyTorch.

### Question 3

**Méthode.** pandas compte les répétitions en une ligne.

```python
import pandas as pd
avis = pd.read_csv("data/demo_reviews.csv")
print(avis.duplicated().sum())                 # lignes qui répètent une ligne précédente
print(avis["review"].nunique())                # textes différents
print(avis["review"].value_counts().head(3))   # les avis les plus répétés
```

**Résultat de l'exécution.**

| Mesure | Valeur |
|---|---|
| Lignes du fichier | 290 |
| Lignes qui répètent un avis déjà présent | 98 |
| Textes différents | 192 |
| Textes écrits plusieurs fois | 51 |
| Avis le plus répété | 6 fois |

Aucun texte ne porte deux étiquettes différentes : les répétitions sont cohérentes.

**Pourquoi c'est un problème.** Mettre des avis de côté sert à mesurer le modèle sur des avis qu'il n'a jamais vus. Avec des répétitions, cette garantie disparaît. Un avis écrit six fois a toutes les chances de se trouver à la fois dans la partie apprentissage et dans la partie test.

Vérification par exécution : on découpe les 290 lignes sans précaution, en 232 avis d'apprentissage et 58 avis de test. Sur ces 58 avis de test, 27 figurent aussi, mot pour mot, dans la partie apprentissage. Pour ces 27 avis, le modèle ne généralise pas : il reconnaît.

**Erreur fréquente.** Croire que `train_test_split` suffit à rendre une mesure honnête. Il sépare des lignes. Il ne sait pas que deux lignes contiennent le même avis.

**À retenir.** On regarde les données avant d'entraîner. Les répétitions se retirent avant le découpage, jamais après.

### Question 4

**Réponse.** Le fichier `entrainer.py` complet est dans le dossier de solution. Voici ses cinq fonctions.

```python
DONNEES = Path("data/demo_reviews.csv")
MODELE = Path("models/e13_service.joblib")
FICHE = Path("models/e13_service.json")
SEUIL = 0.60


def charger(chemin: Path = DONNEES) -> pd.DataFrame:
    avis = pd.read_csv(chemin)
    uniques = avis.drop_duplicates(subset="review").reset_index(drop=True)
    print(f"données    : {len(avis)} lignes, {len(avis) - len(uniques)} doublons retirés, "
          f"{len(uniques)} avis gardés {uniques['label'].value_counts().to_dict()}")
    return uniques


def decouper(avis: pd.DataFrame):
    return train_test_split(avis["review"], avis["label"], test_size=0.2,
                            random_state=42, stratify=avis["label"])


def entrainer(textes, etiquettes):
    chaine = make_pipeline(TfidfVectorizer(), LogisticRegression(max_iter=1000))
    return chaine.fit(textes, etiquettes)


def mesurer(chaine, textes, etiquettes) -> dict:
    predit = chaine.predict(textes)
    return {"avis_test": len(textes),
            "exactitude": round(accuracy_score(etiquettes, predit), 3),
            "f1_macro": round(f1_score(etiquettes, predit, average="macro"), 3)}


def livrer(chaine, mesures: dict) -> None:
    MODELE.parent.mkdir(exist_ok=True)
    joblib.dump(chaine, MODELE)
    fiche = {"date": date.today().isoformat(), "seuil": SEUIL, **mesures}
    FICHE.write_text(json.dumps(fiche, indent=2), encoding="utf-8")
```

**Ce que chaque fonction corrige.**

| Fonction | Défaut du script d'origine qu'elle corrige |
|---|---|
| `charger` | Les 98 répétitions (question 3). `subset="review"` compare les textes, pas les lignes entières. |
| `decouper` | La mesure sur ses propres avis. `stratify` garde la même proportion de positifs et de négatifs des deux côtés. |
| `entrainer` | Le vectoriseur abandonné (question 1). `make_pipeline` range le vectoriseur et le modèle dans un seul objet. Les étiquettes restent en lettres (question 2). |
| `mesurer` | Elle ne reçoit que les avis mis de côté. Elle ajoute le F1 macro, qui tient compte des deux classes à égalité. |
| `livrer` | Le modèle part avec une fiche lisible sans Python : date, seuil, mesures. |

**Pourquoi des fonctions ?** Le script d'origine est une suite de lignes qui s'exécutent à l'import. On ne peut pas réutiliser une étape seule. Avec des fonctions, un autre fichier peut écrire `from entrainer import charger, decouper` : c'est ce que fait `comparer_reseau.py` pour la question 6.

**Le bloc principal.** Il est protégé par `if __name__ == "__main__":`. Sans cette ligne, importer `entrainer` relancerait tout l'entraînement.

```python
if __name__ == "__main__":
    avis = charger()
    x_app, x_test, y_app, y_test = decouper(avis)
    chaine = entrainer(x_app, y_app)
    mesures = mesurer(chaine, x_test, y_test)
    print(f"mesure     : {mesures}")
    livrer(chaine, mesures)
```

**Erreur fréquente.** Appeler `entrainer(avis["review"], avis["label"])` sur tous les avis, puis mesurer sur une partie d'entre eux. Le découpage doit précéder l'apprentissage.

### Question 5

**Résultat de l'exécution.**

```
données    : 290 lignes, 98 doublons retirés, 192 avis gardés {'positive': 99, 'negative': 93}
mesure     : {'avis_test': 39, 'exactitude': 0.769, 'f1_macro': 0.769}
livraison  : models/e13_service.joblib et models/e13_service.json
contrôle   : 'Colis arrivé cassé, aucune réponse du vendeur' -> negative [0.71 0.29] pour ['negative', 'positive']
```

La dernière ligne montre que le défaut de la question 1 a disparu : le fichier rechargé accepte une phrase, et il répond en lettres.

**Comparaison.** Les mêmes réglages donnent trois valeurs, selon la façon de mesurer.

| Façon de mesurer | Avis utilisés | Exactitude |
|---|---|---|
| Sur ses propres avis (script d'origine) | 290 | 0,866 |
| Avis mis de côté, répétitions gardées | 58, dont 27 déjà vus | 0,810 |
| Avis mis de côté, répétitions retirées | 39 | 0,769 |

**Réponse à la collègue.** On annonce 0,769 : c'est la seule valeur mesurée sur des avis que le modèle n'a jamais vus. Sur 39 avis, 30 sont bien classés et 9 sont mal classés.

**La réserve.** 39 avis, c'est peu. Un seul avis pèse 2,6 points d'exactitude. Une vérification complémentaire, faite en découpant les 192 avis en cinq parts qui servent de test à tour de rôle, donne des valeurs de 0,667 à 0,868 selon la part, pour une moyenne de 0,760. La bonne formulation est donc « environ trois avis sur quatre », pas « 76,9 % ».

**À retenir.** L'écart entre 0,866 et 0,769 ne vient pas d'un modèle moins bon. Il vient d'une mesure plus honnête. Le modèle n'a pas changé de réglages.

### Question 6

**Réponse.** Non. On livre le modèle scikit-learn.

**Raisonnement.**

- **Résultat :** sur les 39 avis mis de côté, le réseau obtient 0,744 et le modèle classique 0,769. L'écart est d'un seul avis (29 bien classés contre 30). Le réseau n'apporte donc aucun gain mesurable.
- **Poids :** PyTorch occupe 827 Mo sur le disque, contre 164 Mo pour scikit-learn avec NumPy et SciPy. Chaque machine qui sert le modèle devrait l'installer en plus.
- **Livraison :** le réseau ne se livre pas en un seul fichier. Il faut le fichier des poids, le code qui décrit la forme du réseau, et le vectoriseur à part.
- **Explication :** les deux modèles ont la même forme, un poids par mot et un biais. Le réseau n'a rien de plus à apprendre sur ces données.

Ces valeurs viennent de `comparer_reseau.py`, exécuté avec PyTorch 2.16 sans carte graphique. Les tailles ont été relevées sur la machine de test ; elles varient selon la version et le système.

**À retenir.** Un outil plus puissant ne se choisit pas par principe. On le choisit quand il apporte un gain mesuré qui justifie son coût. PyTorch devient utile quand le modèle n'a plus la forme d'une simple somme pondérée : texte long, images, modèles préentraînés.

### Question 7

**Réponse.** Le fichier `api.py` complet est dans le dossier de solution. Ses trois parties sont les suivantes.

**Le chargement au démarrage.**

```python
DOSSIER = Path(os.environ.get("MODEL_DIR", "models"))


@asynccontextmanager
async def cycle(app: FastAPI):
    try:
        app.state.chaine = joblib.load(DOSSIER / "e13_service.joblib")
        app.state.fiche = json.loads((DOSSIER / "e13_service.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        app.state.chaine, app.state.fiche = None, {}
    yield


app = FastAPI(title="Avis clients", version="1.0.0", lifespan=cycle)
```

Le code placé avant `yield` s'exécute une fois, quand le serveur démarre. Le modèle reste ensuite en mémoire. Si le fichier manque, l'API démarre quand même : elle pourra dire qu'elle n'est pas prête, au lieu de refuser de se lancer.

**Le contrat.**

```python
class Demande(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


class Verdict(BaseModel):
    label: Literal["POSITIVE", "NEGATIVE", "INDETERMINE"]
    score: float
    mots: list[str]
    modele: str
```

`Field` borne l'entrée : FastAPI refuse lui-même un texte vide ou trop long, avec le code 422. `Literal` borne la sortie : l'API ne peut pas renvoyer un quatrième verdict par erreur.

**Les deux routes.**

```python
@app.get("/health")
def sante(request: Request) -> dict:
    return {"status": "ok", "modele_charge": request.app.state.chaine is not None}


@app.post("/v1/predict", response_model=Verdict)
def predire(demande: Demande, request: Request) -> Verdict:
    chaine, fiche = request.app.state.chaine, request.app.state.fiche
    if chaine is None:
        raise HTTPException(503, "modèle indisponible")
    scores = chaine.predict_proba([demande.text])[0]
    meilleur = int(scores.argmax())
    sur = scores[meilleur] >= fiche["seuil"]
    return Verdict(
        label=chaine.classes_[meilleur].upper() if sur else "INDETERMINE",
        score=round(float(scores[meilleur]), 3),
        mots=mots_decisifs(chaine, demande.text, vers_classe_1=meilleur == 1) if sur else [],
        modele=fiche["date"])
```

**Lecture de `predire`.**

- `predict_proba` renvoie deux probabilités, dans l'ordre de `classes_` : négatif, puis positif.
- `argmax` donne la position de la plus haute.
- Le seuil vient de la fiche, pas du code. On peut le changer en réentraînant, sans toucher à l'API.
- Sous le seuil, le verdict est `INDETERMINE` et la liste des mots est vide : on n'explique pas une décision qu'on n'a pas prise.

**Résultat de l'exécution.** L'API a été lancée avec `uvicorn api:app --app-dir e13_service`, puis interrogée avec `curl`.

| Avis envoyé | Code | Réponse |
|---|---|---|
| (santé) | 200 | `{"status": "ok", "modele_charge": true}` |
| Facture erronée et aucun geste commercial | 200 | `NEGATIVE`, score 0,837 |
| Emballage soigné et finitions propres, vraiment. | 200 | `POSITIVE`, score 0,653 |
| Reçu hier | 200 | `INDETERMINE`, score 0,517, aucun mot |
| (texte vide) | 422 | `String should have at least 1 character` |
| (2 001 caractères) | 422 | `String should have at most 2000 characters` |

**Erreur fréquente.** Charger le modèle dans la fonction `predire`. Le fichier serait relu à chaque demande.

### Question 8

**Réponse.**

```python
def mots_decisifs(chaine, texte: str, vers_classe_1: bool, combien: int = 3) -> list[str]:
    vectoriseur, modele = chaine[0], chaine[-1]
    poids = vectoriseur.transform([texte]).toarray()[0] * modele.coef_[0]
    if not vers_classe_1:
        poids = -poids
    ordre = np.argsort(poids)[::-1][:combien]
    vocabulaire = vectoriseur.get_feature_names_out()
    return [str(vocabulaire[i]) for i in ordre if poids[i] > 0]
```

**Lecture ligne par ligne.**

- `chaine[0]` et `chaine[-1]` : la chaîne se lit comme une liste. Le premier élément est le vectoriseur, le dernier est le modèle.
- `vectoriseur.transform([texte]).toarray()[0]` : un tableau de 112 nombres, un par mot du vocabulaire. Il vaut 0 pour les mots absents de l'avis.
- `* modele.coef_[0]` : NumPy multiplie les deux tableaux case par case, en une instruction. On obtient la contribution de chaque mot.
- `poids = -poids` : un coefficient positif pousse vers `classes_[1]`, c'est-à-dire « positive ». Quand le verdict est négatif, on change le signe pour que les mots recherchés soient toujours les plus grands.
- `np.argsort(poids)[::-1][:combien]` : `argsort` renvoie les positions triées de la plus petite valeur à la plus grande. `[::-1]` inverse l'ordre. `[:combien]` garde les trois premières.
- `if poids[i] > 0` : on écarte les mots qui n'ont pas poussé dans le sens du verdict. Un avis de deux mots ne renvoie donc pas trois mots.

**Vérification sur un exemple.** Pour « Produit correct mais livraison en retard », le calcul détaillé donne :

| Mot | Poids TF-IDF | Coefficient | Contribution |
|---|---|---|---|
| livraison | 0,506 | +0,575 | +0,291 |
| en | 0,366 | +0,641 | +0,235 |
| mais | 0,611 | +0,231 | +0,141 |
| produit | 0,487 | −0,181 | −0,088 |

Le verdict est positif. Les trois plus grandes contributions positives sont bien « livraison », « en », « mais », dans cet ordre. « produit » pousse vers le négatif : il est écarté.

**La seule boucle.** La dernière ligne parcourt trois positions au plus, pour retrouver les mots. Le calcul sur les 112 mots du vocabulaire se fait sans boucle.

**Erreur fréquente.** Écrire `for mot in vocabulaire:` avec un test `if mot in texte`. Le résultat est faux pour les mots contenus dans d'autres mots, et le calcul refait à la main le travail du vectoriseur.

### Question 9

**Réponse.** Le verdict est faux. Une livraison en retard est un reproche, et « correct » n'est pas un éloge.

**Ce que révèlent les trois mots.** Le modèle s'est appuyé sur « livraison », « en » et « mais ». Aucun de ces mots n'exprime une opinion. Deux faits l'expliquent, tous deux vérifiés par exécution.

- **Les mots utiles sont inconnus.** « correct » et « retard » ne figurent pas dans le vocabulaire. Aucun des 192 avis ne contient le mot « retard ». Le modèle ne les voit donc pas.
- **Les mots restants penchent par hasard.** Dans les 192 avis, « livraison » apparaît dans 22 avis positifs et 13 négatifs. « en » apparaît dans 42 positifs et 28 négatifs. « mais », dans 10 positifs et 6 négatifs. Le modèle en a déduit que ces mots annoncent un avis positif.

**Ce qu'il faut en conclure.**

- Le modèle ne comprend pas la phrase. Il additionne des poids de mots, appris sur peu d'exemples.
- Le score de 0,632 dépasse le seuil de peu. Un seuil plus haut, par exemple 0,70, aurait classé cet avis `INDETERMINE`, donc à lire par une personne.
- La liste des mots est utile parce qu'elle rend l'erreur visible. Sans elle, on aurait vu un verdict et un score, sans moyen de douter.

**À retenir.** Montrer pourquoi le modèle a décidé ne le rend pas meilleur. Cela permet à la personne qui lit de repérer les décisions fragiles.

### Question 10

**Réponse.** Le fichier `page.py` complet est dans le dossier de solution. Le cœur de la page est ce bloc.

```python
if st.button("Analyser", disabled=not texte.strip()):
    resultat = analyser(texte)
    if "erreur" in resultat:
        st.error(resultat["erreur"])
    else:
        st.session_state.historique.append(
            {"avis": texte, "verdict": resultat["label"], "score": resultat["score"],
             "mots": ", ".join(resultat["mots"])})
        if resultat["label"] == "INDETERMINE":
            st.warning(f"Le modèle ne se prononce pas (score {resultat['score']:.2f}). "
                       "Cet avis est à lire par une personne.")
        else:
            st.success(f"{resultat['label']} (score {resultat['score']:.2f})")
            st.caption("Mots qui ont le plus pesé : " + ", ".join(resultat["mots"]))
```

**Les trois cas.**

| Cas | Ce que renvoie `analyser` | Ce que la page affiche |
|---|---|---|
| Verdict net | La réponse de l'API | `st.success`, puis les mots |
| Verdict incertain | La réponse de l'API, avec `INDETERMINE` | `st.warning` |
| API arrêtée, ou code différent de 200 | `{"erreur": "..."}` | `st.error` |

**Deux points à remarquer.**

- La fonction `analyser` attrape les pannes de réseau et les transforme en message. La page ne reçoit jamais d'exception.
- `st.session_state.historique` garde les avis analysés. Streamlit relance tout le script à chaque clic : sans cette mémoire, le tableau repartirait de zéro.

**Pourquoi un avertissement et pas un succès ?** Une bande verte dit « c'est réglé ». Pour un avis que le modèle n'a pas su classer, ce serait faux : quelqu'un doit encore le lire.

**Résultat de l'exécution.** La page a été lancée avec `streamlit run e13_service/page.py`. Son contrôle de santé répond `ok`. Les trois cas sont vérifiés par les tests de la question 11, pas à l'œil dans un navigateur.

### Question 11

**Réponse.** Le fichier `test_service.py` contient huit tests. Voici les quatre demandés.

```python
def test_le_modele_livre_accepte_du_texte():
    chaine = joblib.load("models/e13_service.joblib")
    assert chaine.predict(["Se casse au bout de deux utilisations"])[0] == "negative"


def test_texte_vide_refuse():
    with TestClient(api.app) as client:
        assert client.post("/v1/predict", json={"text": ""}).status_code == 422


def test_sans_modele(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "DOSSIER", tmp_path)          # un dossier vide
    with TestClient(api.app) as client:
        assert client.get("/health").json()["modele_charge"] is False
        assert client.post("/v1/predict", json={"text": "Un avis"}).status_code == 503


def test_page_verdict_incertain(monkeypatch):
    faux = {"label": "INDETERMINE", "score": 0.52, "mots": [], "modele": "test"}
    monkeypatch.setattr(requests, "post", lambda *a, **k: Reponse(faux))
    page = AppTest.from_file(PAGE).run()
    assert page.button[0].disabled
    page.text_area[0].set_value("Reçu hier").run()
    page.button[0].click().run()
    assert len(page.warning) == 1 and len(page.success) == 0
    assert len(page.session_state.historique) == 1
```

**Ce que chaque test protège.**

| Test | Ce qu'il empêche de revenir |
|---|---|
| `test_le_modele_livre_accepte_du_texte` | Le défaut de la question 1 : un fichier qui ne sait pas lire une phrase |
| `test_texte_vide_refuse` | La suppression accidentelle de la borne `min_length=1` |
| `test_sans_modele` | Une API qui plante au démarrage, ou qui répond 500, quand le fichier manque |
| `test_page_verdict_incertain` | Un verdict incertain affiché comme un succès |

**Trois techniques à connaître.**

- `with TestClient(api.app) as client:` : le bloc `with` déclenche le chargement du modèle, comme un vrai démarrage. Sans `with`, `app.state.chaine` n'existe pas.
- `monkeypatch.setattr(api, "DOSSIER", tmp_path)` : pendant ce test seulement, l'API cherche le modèle dans un dossier vide. Le vrai fichier n'est ni déplacé ni supprimé.
- `monkeypatch.setattr(requests, "post", ...)` : la page croit appeler l'API, et reçoit une réponse fabriquée. Le test ne dépend donc pas d'un serveur lancé.

**Résultat de l'exécution.**

```
$ pytest e13_service -q
8 passed, 1 warning in 3.10s
```

L'avertissement vient de la bibliothèque de test de FastAPI, pas du code de l'exercice.

**Erreur fréquente.** Tester la page en lançant l'API à la main avant `pytest`. Le test échoue alors sur toute machine où l'API n'est pas lancée, sans que le code soit en cause.

### Question 12

**Le fichier `requirements.txt`.**

```
scikit-learn==1.10.0
pandas==3.1.2
fastapi==0.168.4
uvicorn==0.58.0
streamlit==1.69.0
requests==2.34.2
pytest==9.2.0
httpx==0.29.0
```

**PyTorch doit-il y figurer ?** Non. Aucun des cinq fichiers du service ne l'importe. Il a servi à une comparaison (question 6), pas au service. L'ajouter imposerait 827 Mo à chaque installation, pour rien.

NumPy et joblib ne sont pas listés : ils s'installent avec scikit-learn. `httpx` est demandé par l'outil de test de FastAPI.

**Pourquoi fixer les versions ?** Un fichier `.joblib` contient un objet scikit-learn tel qu'il était en mémoire. Il doit être rechargé avec la version qui l'a écrit. Les versions fixées garantissent que la machine de service installe la même.

**Que versionner ?**

| Fichier | Dans Git ? | Raison |
|---|---|---|
| Le code et `requirements.txt` | Oui | C'est ce qu'on écrit et qu'on relit |
| `data/demo_reviews.csv` | Oui, ici | Il est petit (25 Ko), et sans lui l'entraînement ne se refait pas |
| `models/e13_service.json` | Oui | Petit fichier texte : son historique montre l'évolution des mesures |
| `models/e13_service.joblib` | Non | Fichier binaire, que `entrainer.py` reconstruit à la demande |
| `.venv` | Non | Il se reconstruit avec `pip install -r requirements.txt` |

Le fichier `.gitignore` correspondant :

```
.venv/
__pycache__/
.pytest_cache/
models/*.joblib
```

**Résultat de l'exécution.** Dans un dépôt neuf contenant tous ces fichiers, `git add .` puis `git status --short` liste le code, le fichier CSV et la fiche `.json`. Le fichier `.joblib` et le dossier `.venv` n'apparaissent pas.

**À retenir.** Pour un jeu de données volumineux, Git ne convient plus : c'est le rôle de DVC, vu dans la Partie Déploiement.

---

## Les commandes, dans l'ordre

Depuis le dossier `code` :

```
python -m venv .venv
source .venv/bin/activate                      # Windows : .venv\Scripts\Activate.ps1
pip install -r e13_service/requirements.txt
python e13_service/entrainer.py                # écrit le modèle et sa fiche
pytest e13_service -q                          # 8 tests
uvicorn api:app --app-dir e13_service          # l'API, sur le port 8000
streamlit run e13_service/page.py              # la page, dans un second terminal
```

## Barème

| Partie | Questions | Points |
|---|---|---|
| 1. Diagnostiquer | 1 (2), 2 (1), 3 (2) | 5 |
| 2. Réécrire | 4 (3), 5 (1), 6 (1) | 5 |
| 3. Exposer | 7 (2), 8 (2), 9 (1) | 5 |
| 4. Montrer | 10 (2) | 2 |
| 5. Vérifier et livrer | 11 (2), 12 (1) | 3 |

Pour les questions de code, la moitié des points va au code qui fonctionne, l'autre moitié à l'explication.

## Ce qui a été exécuté

Tout le code de la correction a été exécuté sous Linux avec Python 3.13, dans un environnement neuf créé à partir du fichier `requirements.txt` de la solution : l'entraînement, les huit tests, le lancement de l'API et de la page, la séquence Git. La comparaison de la question 6 a été exécutée à part, avec PyTorch 2.16.

Deux points n'ont pas été exécutés : la ligne d'activation pour Windows (`Activate.ps1`), et le rechargement d'un fichier `.joblib` avec une autre version de scikit-learn.
