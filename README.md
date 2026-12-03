# CatGAN semi-supervisé sur MNIST avec 100 étiquettes

Reproduction en PyTorch de la version semi-supervisée de **CatGAN** (*Categorical Generative Adversarial Networks*, Springenberg, ICLR 2016) sur MNIST, avec seulement **100 images étiquetées** (10 par classe). Les 59 900 autres images d'entraînement sont utilisées sans étiquette.

Le projet compare deux modèles qui ont **exactement le même réseau de classification** :

- **Baseline** : le discriminateur entraîné seul, en supervisé, sur les 100 images étiquetées ;
- **CatGAN** : le même discriminateur, entraîné avec un générateur et les données non étiquetées.

## Résultats

Accuracy sur le jeu de test (10 000 images), moyenne ± écart-type sur 9 exécutions (3 tirages des 100 images étiquetées × 3 graines d'entraînement) :

| Méthode | Accuracy de test | Erreur |
|---|---|---|
| Baseline (supervisé, 100 étiquettes) | 91,42 % ± 1,00 | 8,58 % |
| **CatGAN (semi-supervisé)** | **95,68 % ± 2,63** | **4,32 %** |
| CatGAN, article original (Conv-CatGAN, tableau 2) | 98,61 % ± 0,28 | 1,39 % |

Détail par exécution :

| Graine d'échantillonnage | Graine d'entraînement | Baseline | CatGAN |
|---|---|---|---|
| 0 | 3 | 92,51 % | 91,53 % |
| 0 | 4 | 92,48 % | 97,47 % |
| 0 | 5 | 93,07 % | 98,30 % |
| 1 | 3 | 90,85 % | 96,58 % |
| 1 | 4 | 90,15 % | 92,78 % |
| 1 | 5 | 90,81 % | 97,41 % |
| 2 | 3 | 90,15 % | 98,15 % |
| 2 | 4 | 91,21 % | 97,05 % |
| 2 | 5 | 91,57 % | 91,82 % |

<p align="center">
  <img src="figures/acc_comparison.png" width="320" alt="Accuracy de test : baseline vs CatGAN">
</p>

### Analyse

- **Les données non étiquetées aident nettement.** En moyenne, CatGAN divise l'erreur par deux (8,6 % → 4,3 %). Six exécutions sur neuf dépassent 96,5 %, et la meilleure atteint 98,3 %, proche du résultat de l'article.
- **Les résultats sont bimodaux.** Trois exécutions (91,5 %, 92,8 %, 91,8 %) n'apportent presque rien par rapport à la baseline. D'où le grand écart-type (2,63). Ces exécutions ne se distinguent ni par les courbes d'entropie, ni par la qualité des images générées : dans les deux cas, les images ressemblent à des chiffres.
- **Les matrices de confusion montrent d'où viennent ces échecs.** Dans deux des trois exécutions, une partie d'un même chiffre, le 1, est rangée dans le groupe d'un autre chiffre : avec les graines 0 et 3, seuls 43 % des 1 sont bien classés (364 sont prédits 8, 166 prédits 5) ; avec les graines 2 et 5, 302 images de 1 sont prédites 3. Dans la troisième (graines 1 et 4), les erreurs sont plus dispersées (7 → 2, 6 → 0, 5 → plusieurs classes). Aucun chiffre n'est entièrement fusionné avec un autre, et les erreurs vont dans un seul sens (beaucoup de 1 prédits 8, presque aucun 8 prédit 1). Le tirage seul ne suffit pas à expliquer les écarts : avec les mêmes 100 images, les graines d'entraînement produisent des scores différents. Une interaction entre le tirage et les aléas de l'entraînement reste possible.
- **Écart avec l'article** (95,7 % contre 98,6 %). Plusieurs différences d'implémentation peuvent l'expliquer ; elles sont listées plus bas.

### Évolution des entropies (CatGAN, moyenne sur les 9 exécutions)

<p align="center">
  <img src="figures/entropy_curves.png" width="640" alt="Évolution des quatre entropies au fil des epochs">
</p>

- `H_marg_real` ≈ 2,26 et `H_marg_fake` ≈ 2,30 sont proches du maximum log 10 ≈ 2,303. Ces valeurs décrivent la répartition des probabilités entre catégories sur les lots. Elles ne garantissent pas la justesse des prédictions et ne suffisent pas à exclure un effondrement partiel du générateur. Les matrices de confusion complètent ce suivi en localisant les erreurs de classification.
- `H_real` passe de 0,62 à environ 0,06 : le discriminateur devient très sûr de lui sur les vraies images.
- `H_fake` reste élevée (≈ 2,2) : le discriminateur reste incertain sur les images générées, comme le demande l'objectif.

### Images générées

Exemple d'images générées après 10 epochs (graine d'échantillonnage 0, graine d'entraînement 5) :

<p align="center">
  <img src="figures/samples/s0_t5/epoch_010.png" width="240" alt="Images générées par CatGAN">
</p>

Les images de chaque exécution, aux epochs 1, 5 et 10, se trouvent dans `figures/samples/s{graine d'échantillonnage}_t{graine d'entraînement}/`.

## Méthode

### Objectifs

Notons $p(y \mid x)$ la distribution prédite par le discriminateur $D$ sur les $K = 10$ classes, $H$ l'entropie, et $\bar p$ la moyenne de $p(y \mid x)$ sur un batch.

Le discriminateur minimise :

$$
L_D = -H\big[\bar p_{\text{réel}}\big] + \mathbb{E}_{x\backsim X} \big[H\big[p(y \mid x, D)\big] \big] - \mathbb{E}_{z \backsim P(z)} \big[H\big[p(y \mid G(z), D)\big]\big] + \lambda \mathrm{CE}
$$

c'est-à-dire qu'il veut :
- répartir les vraies images sur toutes les classes (entropie marginale élevée) ;
- être sûr de lui sur chaque vraie image (entropie conditionnelle faible) ;
- être incertain sur les images générées (entropie conditionnelle élevée) ;
- classer correctement les 100 images étiquetées (entropie croisée).

Le générateur minimise :

$$
L_G = -H\big[\bar p_{\text{généré}}\big] + \mathbb{E}_{z \backsim P(z)} \big[H\big[p(y \mid G(z), D)\big]\big]
$$

c'est-à-dire qu'il veut produire des images de toutes les classes, sur lesquelles le discriminateur est sûr de lui.

Les entropies sont calculées à partir de `log_softmax` pour éviter `log(0)`. L'entropie marginale est calculée sur la moyenne des probabilités du batch, et non comme une moyenne d'entropies.

### Architectures

Elles suivent le tableau 4 de l'article.

- **Discriminateur** : conv 5×5 32 → max-pool 3×3 → conv 3×3 64 → conv 3×3 64 → max-pool 3×3 → conv 3×3 128 → conv 1×1 10 → fc 128 → fc 10. Chaque couche cachée est suivie de BatchNorm, d'un bruit gaussien (écart-type 0,1, seulement pendant l'entraînement) et d'une LeakyReLU (pente 0,1). Un bruit gaussien est aussi ajouté aux pixels d'entrée.
- **Générateur** : $z \in [0, 1]^{128}$ → fc 7×7×96 → suréchantillonnage ×2 → conv 5×5 64 → suréchantillonnage ×2 → conv 5×5 64 → conv 5×5 1 → sigmoïde. BatchNorm sur toutes les couches sauf la dernière.

### Protocole

- 3 tirages des 100 images étiquetées (`sampling_seeds = [0, 1, 2]`) × 3 graines d'entraînement (`train_random_seeds = [3, 4, 5]`), soit 9 exécutions par méthode.
- Le nombre d'epochs est fixé à l'avance. **Le jeu de test n'est évalué qu'une seule fois, à la fin de l'entraînement**, et ne sert ni à choisir une epoch ni à régler les hyperparamètres.
- La baseline utilise le même discriminateur que CatGAN (avec BatchNorm et bruit), pour que la comparaison mesure uniquement l'apport des données non étiquetées.

| | Baseline | CatGAN |
|---|---|---|
| Optimiseur | Adam, lr 1e-3, StepLR (×0,8 toutes les 100 epochs) | Adam, lr 2e-4, β = (0,5 ; 0,999) |
| Durée | 1 000 epochs × 1 pas = 1 000 pas | 10 epochs × 599 pas ≈ 6 000 pas |
| Taille de batch | 100 | 100 (étiquetées, non étiquetées et générées) |
| λ (poids de l'entropie croisée) | – | 1 |

### Différences avec l'article

- **Optimiseur** : Adam au lieu de SMORMS3 (lr max 0,001).
- **Durée d'entraînement** : 10 epochs seulement.
- **Bruit** : écart-type 0,1. L'article ne donne pas de valeur pour le CNN sur MNIST, mais utilise 0,3 pour la version entièrement connectée.
- **Entropie sous bruit** : l'annexe D de l'article remplace l'entropie conditionnelle par une entropie croisée entre le réseau avec et sans bruit, pour la stabilité numérique. Cela n'est pas implémenté ici.
- **Suréchantillonnage** : `nn.Upsample` (plus proche voisin) au lieu du « perforated up-sampling », et sortie sigmoïde au lieu de LeakyReLU.
- **Évaluation** : 9 exécutions sur 3 tirages d'étiquettes, contre 10 tirages dans l'article.

## Utilisation

### Installation

Python 3.10 ou plus récent :

```bash
pip install torch torchvision datasets numpy matplotlib scikit-learn
```

MNIST est téléchargé automatiquement depuis le Hub Hugging Face (`ylecun/mnist`) au premier lancement.

### Lancer l'entraînement

```bash
python main.py
```

Cette commande entraîne successivement la baseline puis CatGAN (9 exécutions chacun), enregistre les résultats et trace les figures. Avec un GPU, les 9 exécutions de CatGAN prennent environ 30 minutes, et celles de la baseline environ 1 minute.

Tous les paramètres de `config.py` peuvent être modifiés en ligne de commande, par exemple :

```bash
python main.py --gan-epochs 20 --noise-std 0.3 --sampling-seeds 0 1 2 3 4
```

`python main.py --help` affiche la liste complète. Sous Windows, si l'aide provoque une `UnicodeEncodeError`, lancer d'abord `$env:PYTHONIOENCODING="utf-8"` dans PowerShell.

> **Remarque** : `--n-per-class` doit pour l'instant rester à 10. `prepare_dataset.py` vérifie que le jeu étiqueté contient exactement 100 images.

### Retracer les figures sans réentraîner

```python
from utils import make_plots
make_plots("results/", "figures/")
```

La palette bordeaux et rouge et la police DejaVu Sans sont définies dans `utils.py`. Les matrices utilisent un dégradé de rouge dans les cellules ; cette commande régénère les PNG à partir des résultats enregistrés, sans réentraînement.

## Organisation du code

Le [rapport final](rapport/rapport.pdf), les [consignes du projet](docs/consigne-projet.txt) et le [bilan initial de la revue](docs/BILAN_AVANT_RAPPORT.md) sont disponibles dans le dépôt. Le bilan décrit l'état avant la finalisation du rapport.

| Fichier | Rôle |
|---|---|
| `main.py` | Point d'entrée : lecture des arguments, entraînement, figures |
| `config.py` | Hyperparamètres (`DataConfig`, `ModelConfig`, `TrainConfig`) et instance partagée `cfg` |
| `prepare_dataset.py` | Chargement de MNIST et tirage des 100 images étiquetées |
| `model.py` | Discriminateur et générateur |
| `train.py` | Entraînement de la baseline et de CatGAN, calcul des pertes |
| `utils.py` | Graines, logger, sauvegarde JSON, figures |

Fichiers produits :

| Chemin | Contenu |
|---|---|
| `logs/baseline.log`, `logs/catgan.log` | Journal d'entraînement |
| `results/baseline_acc.json`, `results/catgan_acc.json` | Accuracy de test de chaque exécution |
| `results/catgan_history.json` | Entropies moyennes à chaque epoch, pour chaque exécution |
| `results/catgan_cm.json` | Matrice de confusion de CatGAN sur le jeu de test, pour chaque exécution |
| `figures/acc_comparison.png`, `figures/entropy_curves.png` | Figures |
| `figures/confusion/s{i}_t{j}.png` | Matrice de confusion de chaque exécution |
| `figures/samples/` | Images générées |

## Référence

Jost Tobias Springenberg. *Unsupervised and Semi-supervised Learning with Categorical Generative Adversarial Networks*. ICLR 2016. [arXiv:1511.06390](https://arxiv.org/abs/1511.06390)
