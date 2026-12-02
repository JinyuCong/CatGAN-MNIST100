# Bilan du projet CatGAN sur MNIST avec 100 étiquettes

> Bilan initial conservé comme trace de la revue au commit `a0a4179`. Le rapport a depuis été finalisé dans [rapport/rapport.pdf](../rapport/rapport.pdf), et les matrices de confusion ajoutées au commit `3720804` ont été intégrées à son analyse. Les points à terminer ci-dessous décrivent l’état initial, pas le rapport final. Les cours, l’exemple et l’article restent des sources locales extérieures au dépôt.

Date de l'audit : **2 décembre 2026**. État du dépôt étudié : `CatGAN-MNIST100`, commit `a0a4179` (« report », 1er décembre 2026). Les chemins relatifs de ce document partent du dossier `Projet`.

## 1. Diagnostic général

**Le travail expérimental principal existe déjà et permet de rédiger un rapport solide. Le rapport actuel reste toutefois incomplet.** L'implémentation compare une baseline supervisée à CatGAN sur les mêmes tirages de 100 images étiquetées. Les résultats conservés confirment une amélioration moyenne, accompagnée d'une forte variabilité de CatGAN. Il n'est pas nécessaire de recommencer tout le projet pour le terminer.

Les priorités sont de remplir les sections théoriques et méthodologiques, de documenter précisément les adaptations de l'article et de corriger les interprétations insuffisamment étayées. Les matrices de confusion seraient particulièrement utiles pour expliquer les trois exécutions moins performantes. Elles nécessitent une nouvelle exécution ou la récupération de poids/prédictions qui ne figurent pas dans les fichiers fournis.

| Dimension | État constaté | Conséquence pour le rapport |
|---|---|---|
| Problème demandé : MNIST, 100 étiquettes | Réalisé avec 10 exemples par chiffre | Conforme au sujet |
| Baseline sur les seules 100 images | Réalisée, 9 exécutions conservées | Point de comparaison exploitable |
| CatGAN semi-supervisé | Réalisé, 9 exécutions conservées | Résultat principal exploitable |
| Reproduction exacte de l'article | Partielle ; plusieurs adaptations | Présenter une reproduction adaptée de Conv-CatGAN |
| Résultats numériques | JSON, journaux et tableaux concordants | Moyennes et dispersion vérifiées |
| Analyse des erreurs | Hypothèses rédigées, diagnostics par classe absents | À compléter ou à présenter explicitement comme une limite |
| Rapport français | Source LaTeX et PDF de 19 pages | Résultats rédigés, nombreuses sections encore vides |
| Reproductibilité | Graines et historique Git présents | Versions, configuration archivée et poids manquants |
| Code rédigé par les étudiants | Origine impossible à établir par cette revue | Respecter la consigne de l'enseignant pour la suite |

Cet audit ne modifie aucun fichier Python, résultat, figure ni contenu du rapport. Les seules créations sont ce bilan et les consignes pédagogiques du projet.

## 2. Sources examinées et portée des vérifications

### Documents et fichiers consultés

- [Consignes du projet](consigne-projet.txt).
- [Article de Springenberg, ICLR 2016](<../../Springenberg 16 Unsupervised and Semi-supervised Learning with Categorical Generative Adversarial Networks - Copie.pdf>) : 20 pages ; objectifs, section 3.3, résultats MNIST, annexes et tableau 4 notamment.
- Les six fichiers Python de `CatGAN-MNIST100/`, le [README](../README.md), les trois JSON de résultats, les deux journaux, les 29 images et les sources du rapport.
- [Rapport actuel en PDF](../rapport/rapport.pdf) et [source LaTeX](../rapport/rapport.tex).
- Historique Git local : sept commits, du 28 novembre au 1er décembre 2026 ; état initial propre lors de l'audit. Le dépôt possède un remote GitHub ; aucune consultation distante n'a été nécessaire.
- [Rapport de l'exemple RotNet](../../../exemple-projet/project/rapport_MLSD_G2_BENCHEIKHLEHOCINE_BOUTRIK_KRIM.pdf), 20 pages ; trois exports de graphiques `Report baseline.pdf`, `Report Fine tuning.pdf`, `Report RotNet .pdf` ; article de Gidaris et notebooks associés.
- Les trois notebooks de l'exemple : `deep-learning-mnist.ipynb`, `mnist-rotation-transfer-learning.ipynb` et sa variante dans `images/`. Les deux derniers ne sont pas des copies strictement identiques.
- Les dix PDF de [Cours](../../../Cours/) et le [glossaire](../../../Cours/GLOSSARY.md). Les passages directement pertinents ont été rapprochés du code ; certaines diapositives composées d'images ont aussi été examinées visuellement.

Les numéros de page des PDF ci-dessous correspondent aux pages du fichier, en comptant la première page comme page 1. Ceux de l'exemple diffèrent de sa pagination interne.

### Vérifications réellement effectuées

1. Lecture statique de l'implémentation et des documents ; vérification des inclusions de code et de figures dans le LaTeX.
2. Recalcul des moyennes, écarts-types, erreurs, gains et statistiques des entropies à partir des JSON.
3. Rapprochement des neuf paires de graines et des scores entre journaux et JSON, avec prise en compte de l'arrondi des journaux.
4. Compilation syntaxique en mémoire des six fichiers Python, sans créer de bytecode : aucune erreur de syntaxe.
5. Passage avant CPU sur de petits tenseurs aléatoires : sortie du générateur `(2, 1, 28, 28)`, sortie du discriminateur `(2, 10)`. Comptage : **179 752 paramètres pour D**, **874 209 pour G**.
6. Vérification ponctuelle du comportement BatchNorm lorsque les paramètres de D sont gelés : ses statistiques continuent à être mises à jour en mode entraînement.
7. Consultation du journal de compilation LaTeX : PDF de 19 pages produit, sans avertissement ou erreur repéré dans ce journal ; examen visuel des deux premières pages et des figures principales.

**Aucun entraînement ni téléchargement de MNIST n'a été lancé.** Les scores sont validés comme cohérents avec les artefacts fournis ; ils n'ont pas été reproduits par un nouvel entraînement. Le Python système utilisé pour l'audit dispose de PyTorch mais pas de `torchvision`. Cela ne renseigne pas sur l'environnement historique des expériences, qui n'est pas archivé.

## 3. Ce qui a déjà été réalisé

### 3.1 Historique du travail identifiable

| Commit | Date locale | Travail visible |
|---|---|---|
| `fad66d4` | 28/11/2026 | Première organisation des données, modèles et scripts |
| `9efc2fa` | 29/11/2026 | Entraînement supervisé de la baseline |
| `86eb3b5` | 29/11/2026 | Séparation des graines de tirage et d'entraînement |
| `a7a9d02` | 29/11/2026 | Début de l'intégration de l'entraînement GAN |
| `d18798d` | 30/11/2026 | Entraînement CatGAN, résultat annoncé dans le message du commit |
| `c4d2a98` | 01/12/2026 | Version expérimentale finale, BatchNorm/bruit dans D, résultats, figures, README et utilitaires |
| `a0a4179` | 01/12/2026 | Rapport LaTeX et PDF ; traduction de deux commentaires de `model.py` |

L'ancien modèle sans BatchNorm ni bruit existe dans l'historique. En revanche, aucun journal chiffré de l'essai à **85,2 %** cité dans le rapport n'a été trouvé. Le message d'un commit ne remplace pas un résultat d'évaluation conservé. Entre le commit des résultats et celui du rapport, les modifications de `model.py` portent uniquement sur des commentaires.

### 3.2 Inventaire de l'implémentation et des productions

| Fichier ou dossier | Contenu existant | Observation |
|---|---|---|
| [config.py](../config.py) | Paramètres données/modèle/entraînement ; quatre dataclasses ; application récursive des arguments | Fonctionnel pour la configuration MNIST-100 prévue |
| [main.py](../main.py) | Interface de commande ; baseline puis CatGAN puis figures | Lance toutes les expériences successivement |
| [prepare_dataset.py](../prepare_dataset.py) | Chargement MNIST Hugging Face, tirage stratifié, conversion en tenseurs | Masquage effectif des étiquettes du jeu non étiqueté |
| [model.py](../model.py) | Bruit gaussien, blocs convolutionnels, discriminateur et générateur | Architecture compacte, couches classiques |
| [train.py](../train.py) | Baseline, entropies, objectifs CatGAN, alternance D/G, test final | Cœur de la méthode lisible et identifiable |
| [utils.py](../utils.py) | Graines, journaux, JSON, graphiques et grilles d'images | Utilitaires de suivi déjà présents |
| `results/baseline_acc.json` | 9 scores exacts de baseline | Liste ordonnée, sans métadonnées intégrées |
| `results/catgan_acc.json` | 9 scores exacts de CatGAN | Même ordre de graines que la baseline |
| `results/catgan_history.json` | 9 historiques de 10 époques, 4 entropies par époque | Les pertes ne sont pas stockées dans ce JSON |
| `logs/baseline.log` | 112 lignes ; coût et accuracy d'entraînement tous les 100 cycles ; test final | Courbes partielles récupérables sans réentraînement |
| `logs/catgan.log` | 112 lignes ; pertes D/G/CE et entropies à chaque époque ; test final | Courbes des pertes récupérables sans réentraînement |
| `figures/` | Comparaison des scores, entropies, 27 grilles générées | 3 instantanés × 9 exécutions, aux époques 1, 5 et 10 |
| `rapport/` | LaTeX, PDF et fichiers de compilation | Annexes alimentées directement par les six fichiers Python |

L'ensemble Python représente **721 lignes physiques**, commentaires et lignes vides compris. Il n'y a pas de framework expérimental lourd. La partie dataclasses/configuration récursive et certains utilitaires sont plus élaborés que le calcul scientifique lui-même ; cela ne justifie pas une réécriture générale.

### 3.3 Données et protocole réellement implémentés

- Source : `ylecun/mnist`, chargée avec `datasets.load_dataset`.
- Ensemble officiel d'entraînement : **60 000 images**, forme **1 × 28 × 28**, niveaux de gris.
- Pour chaque graine de tirage **0, 1, 2**, sélection sans remise de **10 images de chaque classe** : **100 images étiquetées** et **59 900 images non étiquetées**.
- Les étiquettes originales servent à constituer le tirage stratifié. Les images du complément sont ensuite fournies à l'entraînement CatGAN sans leurs étiquettes ; elles ne servent pas à une perte supervisée.
- Jeu officiel de test : **10 000 images**, distinct du jeu d'entraînement.
- Pixels convertis en `float32`, divisés par 255 : intervalle **[0, 1]**. Il s'agit d'une mise à l'échelle, pas d'une standardisation de moyenne nulle et variance unité.
- Graines d'entraînement **3, 4, 5**, croisées avec les trois tirages : **9 exécutions par méthode**, **18 au total**.
- Pour une paire de graines donnée, les deux méthodes utilisent les mêmes 100 images ; les tirages sont déterministes avec `numpy.default_rng`.
- Le code courant évalue le test après l'entraînement de chaque modèle, sans calcul de l'accuracy de test à chaque époque.
- Il n'existe pas de validation séparée dans le protocole courant. Le rapport indique que des versions préliminaires consultaient le test pendant le développement ; cette limite doit rester visible.

### 3.4 Modèles et entraînement

Le discriminateur produit **10 logits**, convertis en probabilités par softmax pour les entropies et les prédictions. Ce n'est pas une sortie binaire réel/faux ni une classification à 11 classes.

| Étape du discriminateur | Taille de sortie, hors dimension de batch |
|---|---|
| Entrée et bruit gaussien | 1 × 28 × 28 |
| Convolution 5 × 5, padding 2 | 32 × 28 × 28 |
| Max-pooling 3 × 3, stride 2 | 32 × 13 × 13 |
| Convolutions 3 × 3, padding 1 | 64 × 13 × 13, puis 64 × 13 × 13 |
| Max-pooling 3 × 3, stride 2 | 64 × 6 × 6 |
| Convolution 3 × 3, puis 1 × 1 | 128 × 6 × 6, puis 10 × 6 × 6 |
| Aplatissement | 360 |
| Couche dense cachée | 128 |
| Couche dense finale | 10 logits |

Les blocs cachés de D utilisent BatchNorm, bruit gaussien d'écart-type **0,1** et LeakyReLU de pente **0,1**. Le bruit est désactivé avec `eval()`. La couche finale est linéaire, sans BatchNorm ni bruit.

Le générateur reçoit un bruit uniforme **z ∈ [0,1]^128**, le projette en **96 × 7 × 7**, applique deux suréchantillonnages par voisin le plus proche et des convolutions, puis une sigmoïde : sortie **1 × 28 × 28**. Il utilise BatchNorm et LeakyReLU dans les couches cachées. Les images d'une exécution sont comparées avec un même bruit fixe de 64 vecteurs.

| Paramètre | Baseline | CatGAN |
|---|---|---|
| Modèle de classification | Même discriminateur | Même discriminateur |
| Données supervisées | 100 images | Les mêmes 100 images |
| Données supplémentaires | Aucune | 59 900 images sans étiquette |
| Optimiseur | Adam, lr = 10⁻³, coefficients par défaut | Adam, lr = 2 × 10⁻⁴, β = (0,5 ; 0,999) |
| Calendrier du pas | StepLR : × 0,8 tous les 100 cycles | Pas fixe |
| Durée | 1 000 cycles | 10 époques sur le complément non étiqueté |
| Batch | 100 | 100 |
| Mises à jour | 1 000 | 5 990 de D et 5 990 de G |
| Terme supervisé | Entropie croisée | Entropie croisée, λ = 1 |

Avec les paramètres actuels, les 100 images étiquetées forment un seul batch. CatGAN réutilise ce batch à chaque étape non supervisée, donc pour **5 990 termes supervisés**, contre 1 000 étapes pour la baseline. Dire simplement « 1 000 époques contre 10 » masquerait cette différence.

### 3.5 Objectifs et cohérence mathématique

En notant `p_D(y|x)` la sortie softmax, `H_cond` la moyenne des entropies individuelles et `H_marg` l'entropie de la moyenne des probabilités du batch, le code minimise :

\[
L_D = -H_{\mathrm{marg,r\acute eel}} + H_{\mathrm{cond,r\acute eel}}
      -H_{\mathrm{cond,g\acute en\acute er\acute e}} + \lambda\,CE,
\]

\[
L_G = -H_{\mathrm{marg,g\acute en\acute er\acute e}}
      +H_{\mathrm{cond,g\acute en\acute er\acute e}}.
\]

Les signes correspondent au comportement souhaité : D doit être confiant sur le réel, incertain sur le généré et utiliser les classes ; G recherche des prédictions confiantes et réparties entre les classes. Le terme supervisé est bien minimisé. Les probabilités des étiquettes ne sont pas utilisées dans le terme non supervisé.

`cond_entropy` utilise `log_softmax`. `marginal_entropy` moyenne les probabilités avant de calculer leur entropie, avec un petit epsilon dans le logarithme. La distinction entre ces deux entropies est correctement implémentée. L'interprétation par information mutuelle, **I(X;Y) = H(Y) − H(Y|X)**, reste à expliquer dans le rapport ; elle constitue le lien central avec RIM dans l'article.

### 3.6 Résultats numériques vérifiés

Tous les chiffres ci-dessous viennent des JSON existants. L'écart-type affiché est celui de `numpy.std`, avec **ddof = 0**. Il décrit la dispersion des neuf résultats ; ce n'est pas un intervalle de confiance.

| Méthode | Accuracy moyenne | Écart-type en points | Erreur moyenne | Médiane |
|---|---:|---:|---:|---:|
| Baseline | 91,4222 % | 1,0013 | 8,5778 % | 91,21 % |
| CatGAN | 95,6767 % | 2,6327 | 4,3233 % | 97,05 % |

Le gain moyen exact est de **4,2544 points**, soit une réduction relative de l'erreur de **49,60 %**. La différence entre les moyennes déjà arrondies, 95,68 − 91,42 = 4,26, explique l'écart apparent avec le gain **4,25** indiqué dans le rapport. Conserver les valeurs exactes jusqu'au dernier arrondi.

| Graine de tirage | Graine d'entraînement | Baseline | CatGAN | Gain en points |
|---:|---:|---:|---:|---:|
| 0 | 3 | 92,51 % | 91,53 % | −0,98 |
| 0 | 4 | 92,48 % | 97,47 % | +4,99 |
| 0 | 5 | 93,07 % | 98,30 % | +5,23 |
| 1 | 3 | 90,85 % | 96,58 % | +5,73 |
| 1 | 4 | 90,15 % | 92,78 % | +2,63 |
| 1 | 5 | 90,81 % | 97,41 % | +6,60 |
| 2 | 3 | 90,15 % | 98,15 % | +8,00 |
| 2 | 4 | 91,21 % | 97,05 % | +5,84 |
| 2 | 5 | 91,57 % | 91,82 % | +0,25 |

CatGAN dépasse la baseline dans **8 cas sur 9** ; le gain dépasse 2,5 points dans **7 cas sur 9**. Six scores forment un groupe élevé (**97,49 ± 0,59 %**) et trois un groupe inférieur (**92,04 ± 0,53 %**). Cela rend la variabilité importante à présenter, sans prétendre établir une loi bimodale générale à partir de neuf observations.

Les neuf exécutions ne correspondent qu'à **trois jeux de 100 images distincts**. Elles partagent aussi le même test ; éviter de les présenter comme neuf tirages indépendants d'étiquettes ou de déduire une significativité statistique non étudiée.

Les entropies sont finies et comprises entre 0 et log(10), à la précision numérique près :

| Mesure enregistrée | Moyenne à l'époque 1 | Moyenne à l'époque 10 | Écart-type final |
|---|---:|---:|---:|
| H_marg_real | 2,2762 | 2,2613 | 0,0006 |
| H_marg_fake | 2,2999 | 2,3018 | 0,0003 |
| H_real | 0,6180 | 0,0599 | 0,0117 |
| H_fake | 2,0775 | 2,2272 | 0,0268 |

Ces valeurs correspondent au README et à la discussion existante. Leur stabilité ne démontre ni l'absence de confusion entre chiffres ni la stabilité de l'accuracy. L'interprétation de `H_fake` demande en outre la précision exposée en section 7.

## 4. Conformité aux consignes et état du rapport

Le fichier `consigne-projet` exige : prédiction MNIST avec 100 étiquettes, description des méthodes, baseline limitée aux 100 exemples, résultats, références et code commenté en annexe. Il indique l'envoi du rapport à l'adresse de l'enseignant, mais **aucune date de remise n'y est renseignée**. Aucune longueur de rapport, architecture imposée ou obligation de reproduire les autres jeux de données de l'article n'y apparaît.

La demande supplémentaire de l'utilisateur précise : **code non généré par IA, simple et maîtrisé ; rapport en français**. Ces contraintes sont consignées dans les consignes pédagogiques du projet. Une annexe IA présente dans un ancien exemple ne les annule pas.

| Exigence / partie | État expérimental ou documentaire | À terminer |
|---|---|---|
| MNIST avec 100 étiquettes | Réalisé | Expliquer clairement le tirage stratifié |
| Description des méthodes | Code et README disponibles | Rédiger les explications dans le rapport |
| Baseline sur 100 exemples | Réalisée | Remplir sa section : modèle, entraînement, résultat |
| Résultats obtenus | Section 4 largement rédigée | Réviser les affirmations et ajouter les diagnostics retenus |
| Références | Six entrées bibliographiques | Ajouter les citations dans les parties à rédiger ; citer les cours utiles |
| Code commenté en annexe | Les six fichiers sont inclus par `lstinputlisting` | Relire les commentaires et vérifier le PDF final |
| Français | Langue du texte actuel et configuration LaTeX correctes | Franciser si possible les légendes des figures |

La source comporte **21 mentions `TODO`**. Les sections suivantes sont essentiellement des plans commentés :

- Résumé et introduction.
- Données et découpage ; rappel sur les GAN ; présentation générale de CatGAN.
- Définitions des entropies ; objectifs D/G : les équations affichent actuellement seulement `L_D =` et `L_G =`.
- Extension semi-supervisée ; architectures : tableau vide.
- Détails d'entraînement et différences avec l'article.
- Section baseline : modèle, entraînement et résultat.
- Conclusion ; vérification des auteurs et nettoyage des commentaires bibliographiques devenus obsolètes.

Le PDF de 19 pages contient environ **6 pages avant le développement des annexes**, avec des titres vides, puis une longue annexe de code. Sa compilation réussie ne signifie donc pas que le rapport est prêt. L'exemple a une longueur totale comparable, mais un corps explicatif beaucoup plus complet.

## 5. Comparaison avec l'article de Springenberg

### Acquis à conserver

- Le choix de **Conv-CatGAN semi-supervisé sur MNIST, avec 100 étiquettes**, répond au sujet.
- Le discriminateur à 10 classes, les objectifs d'entropie, la perte supervisée et l'alternance D/G reprennent le cœur de la méthode.
- La taille de batch 100, le bruit latent uniforme de dimension 128, BatchNorm et LeakyReLU sont cohérents avec les choix de l'article.
- Les résultats sont comparés à la bonne ligne : **Conv-CatGAN semi-supervisé, tableau 2, page 8 : erreur 1,39 ± 0,28 %**, donc accuracy **98,61 ± 0,28 %**. Le résultat PI-MNIST du tableau 1 concerne un autre réseau et ne doit pas servir de cible directe au CNN.
- Le projet reconnaît déjà plusieurs adaptations ; il ne revendique pas le score de l'article comme un résultat personnel.

### Différences à rendre explicites

| Point | Article fourni | Projet actuel | Mise à jour nécessaire |
|---|---|---|---|
| Générateur, projection initiale | **8 × 8 × 96**, tableau 4, p.14 | **7 × 7 × 96**, `model.py`, lignes 57 et 73 | Différence absente de la liste actuelle ; l'ajouter. Le 7 × 7 avec deux doubles résolutions produit bien 28 × 28 dans l'adaptation actuelle |
| Suréchantillonnage | Perforated up-sampling | Voisin le plus proche | Expliquer l'adaptation ; ne pas présenter les opérations comme identiques |
| Sortie du générateur CNN | LeakyReLU dans le tableau 4 | Sigmoïde, cohérente avec les pixels [0,1] | Déjà indiqué dans le README ; à écrire dans le rapport |
| Optimiseur | SMORMS3, pas maximum 0,001, annexe D p.14 | Adam | Choix simple enseigné en cours, acceptable comme adaptation ; l'effet n'est pas mesuré isolément |
| Entropie avec bruit | Comparaison de sorties avec/sans bruit et troncature des probabilités à 10⁻⁴, annexe D p.14 | Entropie directe des sorties bruitées ; `log_softmax`/epsilon | La stabilité numérique employée n'est pas la même procédure |
| Bruit du discriminateur | Écart-type 0,3 pour le réseau entièrement connecté PI-MNIST, p.15 ; pas de valeur CNN MNIST explicite dans ce passage | 0,1 | Ne pas affirmer que le CNN original impose nécessairement 0,3 |
| Durée | Le nombre exact d'époques du CNN MNIST n'est pas précisé dans les passages de protocole consultés | 10 époques | Dire « budget retenu de 10 époques » ; ne pas inventer une durée de référence |
| Validation | L'article indique conserver 10 000 exemples d'entraînement pour validation, section 4.2 p.8 | Aucun ensemble de validation ; 60 000 images exploitées au total | Différence actuellement absente ; signaler le protocole différent et le budget d'étiquettes associé |
| Répétitions | Le texte du tableau 1 indique 10 jeux étiquetés ; le tableau 2 n'en répète pas la précision | 3 tirages × 3 graines | Dire exactement ce qui est connu ; neuf exécutions ne sont pas dix tirages |
| Autres expériences | PI-MNIST, CIFAR-10, synthétique, non supervisé et évaluation générative | MNIST semi-supervisé uniquement | Périmètre adapté au sujet ; aucune nécessité de tout reproduire |

Le rapport actuel affirme dans la légende de son tableau que les lignes du tableau 2 de l'article sont moyennées sur 10 tirages. La mention explicite des 10 tirages se trouve dans la légende du **tableau 1** ; reformuler prudemment pour ne pas attribuer au tableau 2 une précision qu'il ne donne pas lui-même.

Le discriminateur suit largement la succession des couches du tableau 4. Le padding et les dimensions intermédiaires sont des choix rendus explicites par le code ; le tableau de l'article ne les spécifie pas tous. Écrire « architecture inspirée du tableau 4, adaptée comme suit » est plus précis que laisser entendre une identité complète.

Une reproduction exacte n'est pas nécessaire pour présenter des résultats valables. Il faut expliquer les choix et ne pas attribuer l'écart de **2,93 points d'accuracy moyenne** à une cause unique sans expérience contrôlée.

## 6. Comparaison avec le projet exemple RotNet

### 6.1 Ce que l'exemple apporte à la présentation

Le rapport exemple présente une introduction, les données et leur préparation, les architectures, l'environnement, les expériences, les critères d'évaluation, les résultats, une analyse qualitative, une conclusion et des annexes. Il contient des courbes de coût/accuracy, une matrice de confusion, des visualisations des filtres et des activations.

| Élément | Exemple RotNet | Projet CatGAN | Action pertinente |
|---|---|---|---|
| Corps du rapport | Méthode et protocole rédigés | Beaucoup de sections vides | Compléter en priorité |
| Baseline | Plusieurs profondeurs de CNN | Même D pour baseline et CatGAN | Conserver ce contrôle de l'architecture |
| Expériences | Profondeurs et niveaux de représentation | Répétitions des deux méthodes | Les répétitions sont déjà un point fort ; une petite ablation ciblée suffit si souhaitée |
| Courbes | Coût et accuracy train/validation | Entropies et moyenne des scores ; pertes dans les logs | Exploiter les journaux avant tout nouveau calcul |
| Confusion | Matrice affichée | Absente | Diagnostic le plus utile pour les faibles scores |
| Exemples classés | Présents en annexe | Seulement des images générées | Ajouter quelques réussites/erreurs du classifieur si nouvelle évaluation |
| Filtres et activations | Présents | Absents | Illustration facultative, liée au CM2 |
| Génération | Pas l'objectif principal de RotNet | 27 grilles, bruit fixe | Analyse spécifique à CatGAN déjà disponible |
| Variabilité | Comparaison de configurations, sans série comparable de répétitions documentée | 9 exécutions par méthode | Force propre au projet CatGAN |
| Environnement | Sous-section dédiée | GPU annoncé, dépendances peu détaillées | Documenter les versions réellement utilisées |
| Bibliographie | Références surtout logicielles dans sa section dédiée | Article cible et références scientifiques déjà présents | Garder cette base et citer chaque méthode |

### 6.2 Pourquoi les scores ne sont pas directement comparables

Dans le notebook principal de l'exemple, fonctions `fine_tune_classification_level` et `train_from_scratch` (**cellules 24 et 37, numérotation à partir de 0**), les 100 images sont réparties en :

- **70 images d'entraînement** : 7 par classe.
- **10 images de validation** : 1 par classe.
- **20 images de test** : 2 par classe, prises dans l'ensemble officiel d'entraînement.

Votre projet entraîne le terme supervisé sur **100 images** et évalue sur le **test officiel de 10 000 images**. Le 90 % de l'exemple et votre 95,68 % ne mesurent donc pas la même expérience. Sur son test de 20 images, une erreur change l'accuracy de **5 points** ; sur votre test, elle la change de **0,01 point**.

Le score proche de **99,5 % de RotNet** concerne la **prédiction de rotation**, pas la reconnaissance des dix chiffres avec 100 étiquettes. Il ne faut pas le comparer à votre accuracy de classification.

### 6.3 Limites de l'exemple à ne pas recopier

1. Le rapport annonce 60 000 images de pré-entraînement, mais `pretrain_rotation` (cellule 14) construit ses indices sur les **40 000 premières images**, dont **32 000 pour l'entraînement et 8 000 pour la validation**. L'exemple n'est pas une référence infaillible de concordance texte/code.
2. Le tirage du fine-tuning utilise `torch.randperm` sans générateur local, alors que la baseline utilise un générateur fixé à 42. Le code ne garantit donc pas les mêmes images entre ces deux branches, contrairement à votre protocole courant.
3. Une matrice portant sur deux images par classe apporte un aperçu très limité. Vos diagnostics doivent utiliser le test officiel, puis être interprétés comme diagnostics, sans servir à choisir de nouveaux réglages.
4. Les explications sur les représentations ou la robustesse dépassent parfois ce que les seules images permettent de prouver. Une visualisation de filtres reste illustrative.
5. L'annexe « Assistance par IA » de l'exemple, p.20 du PDF, ne donne aucune autorisation de génération du code pour le présent projet. La consigne spécifique communiquée pour votre rendu prévaut.

**À reprendre : la clarté de la structure et les diagnostics pertinents. À conserver chez vous : le test officiel, les répétitions, l'architecture commune et l'analyse explicite des limites.** Il n'est pas nécessaire d'introduire RotNet, un fine-tuning ou plusieurs profondeurs dans CatGAN pour ressembler à l'exemple.

## 7. Points à corriger, vérifier ou nuancer

### 7.1 Comparaison contrôlée, mais pas isolation d'un effet unique

Le README et la section baseline affirment que l'architecture commune mesure « uniquement l'apport des données non étiquetées ». Cette formulation est trop forte. Outre ces données, CatGAN ajoute un générateur et des termes d'entropie ; le taux d'apprentissage, les coefficients d'Adam, le calendrier et le nombre de mises à jour diffèrent aussi.

Formulation recommandée : **« Nous comparons le même classifieur entraîné en supervisé seul à son entraînement dans le cadre CatGAN, sur les mêmes 100 images étiquetées. »** Cela suffit pour le sujet. Une expérience à budget d'optimisation rapproché ou une ablation des termes pourrait isoler certains effets, mais n'est pas exigée dans les consignes.

### 7.2 Entropie des images générées enregistrée pendant le pas de G

Dans `train.py`, `H_fake_b` est obtenu une première fois lors du calcul de la perte de D (ligne 218), puis **écrasé** par le retour de `compute_loss_gen` (ligne 227). La valeur cumulée et sauvegardée (ligne 240) est donc celle du **pas de G**, après la mise à jour de D, sur de nouvelles images et une nouvelle réalisation du bruit.

Cela ne change pas les pertes optimisées, mais change la lecture du graphique : `H_fake` n'est pas exactement l'entropie qui a servi dans `L_D`. Les entropies réelles et générées du graphique proviennent de passages différents. Avec les journaux actuels, on ne doit pas supposer pouvoir reconstruire `L_D` à partir de tous les termes affichés comme s'ils venaient d'un même passage.

**Avant le rapport :** expliquer la mesure existante. Pour une future collecte, les étudiants pourront distinguer les valeurs des pas D et G, sans modifier rétrospectivement les résultats.

### 7.3 Geler des paramètres ne fige pas BatchNorm

Lors du pas de G, D reste en mode entraînement ; `requires_grad_(False)` empêche les gradients sur ses paramètres, mais ne bloque pas la mise à jour de ses statistiques BatchNorm. De même, le passage de G sous `no_grad()` lors du pas D laisse son BatchNorm actif. Au test, D utilise ensuite des statistiques accumulées sur des passages successifs réels, générés et étiquetés.

Le petit passage avant d'audit confirme le compteur BatchNorm de D qui augmente malgré les poids gelés. **L'effet sur les trois scores faibles n'est pas établi.** C'est un choix d'implémentation à comprendre et à documenter, pas une cause prouvée. Passer mécaniquement D en `eval()` pendant le pas G changerait aussi le bruit et la normalisation utilisés dans l'objectif : ne pas appliquer cette modification sans réflexion et expérience séparée.

### 7.4 Conclusions sur les scores faibles trop catégoriques

Dans `rapport.tex`, paragraphes « Une distribution bimodale » et « Origine possible des exécutions moins bonnes » :

- Voir un faible score pour chaque tirage et chaque graine ne permet pas de conclure que l'échec « n'est lié ni » au tirage « ni » à l'initialisation. Cela montre seulement **l'absence d'une graine systématiquement défaillante dans cette petite grille**, avec des interactions possibles.
- Une entropie marginale proche de 2,26 ne suffit pas à **exclure** toutes les fusions/confusions de classes. D'autres erreurs ou rééquilibrages peuvent conserver une marginale similaire ; la mesure est aussi une moyenne de batchs d'entraînement, pas une matrice de test.
- L'idée d'une mauvaise correspondance entre groupes et chiffres est plausible, mais les matrices de confusion manquent. La conserver comme hypothèse.
- Des entropies stables ne démontrent pas un équilibre adverse réussi. Écrire qu'elles montrent une dynamique régulière pour les quantités suivies.
- La conclusion « le discriminateur domine le jeu » doit rester une interprétation compatible avec les entropies élevées sur le généré ; elle n'est pas une mesure directe de l'optimalité de D ou de G.

### 7.5 Images générées et absence d'effondrement

L'examen visuel des grilles finales `s0_t5` et `s0_t3` montre des tracés variés, souvent reconnaissables comme des chiffres, avec des ambiguïtés. Il ne révèle pas de répétition évidente d'une seule image dans ces exemples.

En revanche, **64 images différentes ne prouvent pas la couverture de tous les modes**, ni l'absence d'effondrement partiel. Une entropie marginale élevée sur le généré peut simplement résulter de prédictions individuelles presque uniformes. Le rapport l'explique déjà en partie ; aligner le README, qui emploie une formulation plus affirmative. Écrire « diversité apparente dans les échantillons présentés » plutôt que « absence d'effondrement démontrée ».

### 7.6 Expériences mentionnées sans preuve suffisante

La section résultats rapporte :

- Une baseline préliminaire à **85,2 %** sans BatchNorm ni bruit.
- Une simulation de **20 000 batchs** avec entropies **2,255 ± 0,022** et **2,124 ± 0,034**, et une valeur après permutation de classes.
- Un GPU **RTX 4060 portable**.

L'historique confirme une ancienne architecture sans BatchNorm/bruit, mais pas son score exact. Aucun script, résultat ou protocole de simulation n'a été retrouvé, ni enregistrement matériel dans les journaux courants. **Récupérer les traces originales et les paramètres précis auprès du groupe, ou retirer les valeurs invérifiables.** Ne pas présenter ces chiffres comme vérifiés par cet audit. Les horodatages sont compatibles avec des entraînements CatGAN de quelques minutes, mais n'identifient pas le GPU.

### 7.7 Reproductibilité et limites pratiques du code courant

| Point | Constat | Action minimale proposée aux étudiants |
|---|---|---|
| Environnement | Pas de fichier de dépendances versionnées ni versions d'exécution dans les logs | Noter les versions historiques connues, OS, CUDA et matériel ; ne pas remplacer par l'environnement de l'audit |
| Poids et prédictions | Aucun `.pt`, `.pth`, checkpoint ou tableau de prédictions trouvé | Pour une relance utile, conserver poids finaux et/ou vrais labels + prédictions, avec les graines |
| Métadonnées | Listes JSON sans identifiants de graines ou copie des réglages | Ajouter un petit relevé d'expérience, rédigé par les étudiants, associant fichier, graines et paramètres |
| Tirages | Graines conservées, indices originaux non archivés | Conserver les indices choisis ou identifier précisément la version de données et de NumPy |
| Relance | `main.py` relance les deux méthodes ; noms de sorties fixes | Archiver l'état existant et utiliser des sorties distinctes ; ne pas écraser les résultats de référence |
| Graines GPU | Déterminisme demandé avec `warn_only=True` | Parler de reproductibilité recherchée, pas de garantie bit à bit entre matériels et versions |
| `--batch-size` | CatGAN ne prend que le premier batch étiqueté, via `next(iter(...))` | Avec une valeur inférieure à 100, une partie des étiquettes serait ignorée ; garder 100 pour le protocole actuel |
| Paramètres de données | Assertions figées à 100/59 900 ; sorties de D figées à 10 | Ne pas annoncer une généralité inexistante ; garder MNIST, 10 classes, 10 étiquettes par classe |
| Simplification | Configuration récursive, CLI et logging plus génériques que nécessaire ; quelques imports inutilisés | Nettoyage limité si effectué par les étudiants ; priorité aux calculs compréhensibles, sans nouvelle infrastructure |
| Commentaires | « entropie des contours » dans le retour de `compute_loss_gen` ; type `std: int` pour un écart-type réel | Corriger ces imprécisions lors de la relecture humaine du code |
| Chemins des données | `load_dataset` utilise le cache par défaut, sans chemin vers Assets | Pour les futurs téléchargements, configurer le cache vers `C:\Assets` avant le lancement |

Dans le Python système de l'audit, `torchvision` manque alors que `utils.py` importe `torchvision.utils.save_image` et que `train.py` importe `utils.py`. **Une exécution complète n'a donc pas été validée dans cet environnement.** Le README liste bien cette dépendance ; utiliser l'environnement original ou préparer un environnement approprié avec les versions documentées.

## 8. Liens avec les cours et le glossaire

Les méthodes déjà utilisées sont largement classiques et raccordées aux supports. Le rapport doit montrer cette compréhension avec quelques explications ciblées, sans réciter tous les cours.

| Notion et source locale | Déjà présent | Explication ou contrôle à ajouter |
|---|---|---|
| CNN, convolution, stride/padding, pooling : **CM2, p.18–40** | Blocs convolutifs et pooling | Donner les dimensions intermédiaires, le rôle de la convolution 1 × 1 et du passage dense |
| Cross-entropy et softmax : **CM1, p.77** ; glossaire « Cross-Entropy Loss » | Calcul correct depuis les logits | Expliquer pourquoi le classifieur a 10 sorties et pourquoi on minimise CE |
| Adam : **CM1, p.69–70 ; CM3, p.11 et 44** | Optimiseur des deux méthodes | Justifier un choix connu du cours et expliciter les différences de réglage |
| BatchNorm : **CM1, p.91–93** ; glossaire correspondant | Dans D et G | Expliquer statistiques de batch à l'entraînement et statistiques fixes au test |
| Vérifications basiques : **CM3, p.4** | Baseline à accuracy d'entraînement 100 % ; formes vérifiées dans l'audit | Ne pas revendiquer des sanity checks historiques non conservés ; la réussite de la baseline est un contrôle partiel |
| Validation et hyperparamètres : **CM3, p.5–6 ; Note_descente_gradient, p.15–16** | Test final dans le code courant | Rendre explicite l'absence de validation et l'influence possible du test pendant les essais préliminaires |
| Sur-apprentissage et courbes : **CM3, p.7–11 ; Note_descente_gradient, p.16–17** | Logs de coûts et accuracy d'entraînement baseline | Tracer les données déjà disponibles et discuter 100 % train contre 91,42 % test, sans inventer des courbes de validation |
| Autograd et mise à jour : **CM3, p.40–44** | `zero_grad`, `backward`, `step`, gel des paramètres | Expliquer l'alternance D/G et distinguer gradients et état BatchNorm |
| GAN et jeu adverse : **CM6, p.26–39** | D et G entraînés en alternance | Présenter le GAN classique puis le passage au classifieur catégoriel |
| Effondrement et instabilité : **CM6, p.42–43** ; glossaire « Mode Collapse » | Entropies et images suivies | Séparer qualité visuelle, diversité, confiance et accuracy |
| Génération MNIST : **CM6, p.57–59**, diapositives en images | Mise à l'échelle [0,1], latent 128, projection 7 × 7, sortie sigmoïde | Exemples de composants enseignés ; ils ne constituent pas une spécification de CatGAN |
| Suréchantillonnage : **CM_segmentation, p.8**, schémas voisin / « bed of nails » | Voisin le plus proche | Illustrer pourquoi ce choix diffère du perforated up-sampling |
| Faible nombre d'étiquettes et auto-supervision : **CM7, p.1–2 et 14–17** | Motivation commune avec RotNet | Distinguer entraînement conjoint semi-supervisé CatGAN et tâche prétexte de rotation suivie d'un transfert |
| Keras Cheat Sheet | Aide sur couches, entraînement et métriques | Pas d'obligation de passer à Keras : le cours contient aussi PyTorch |
| RNN, attention et autres modèles | CM4, CM5 ; sections avancées des autres CM | Aucune nécessité de les ajouter à ce sujet |

Le glossaire est un index de travail utile. Il n'a pas d'entrée dédiée à **CatGAN**, ni de définition autonome de ses entropies conditionnelle/marginale et de leur lien à l'information mutuelle. Ces points doivent être expliqués à partir de l'article, p.4–6 et annexe B p.13. Un mini-glossaire de projet suffit ; il n'est pas nécessaire de réécrire le glossaire général.

Les renvois du glossaire doivent être contrôlés avant citation : par exemple, son entrée BatchNorm renvoie à CM2 p.65, qui montre surtout un bloc ResNet. Pour la définition et le comportement au test, **CM1 p.91–93** est la référence locale directement vérifiée.

Deux précautions pédagogiques : **CatGAN n'est pas un cGAN conditionnel** au sens d'un générateur recevant une étiquette ; ici G reçoit seulement z. Et le GAN conditionnel du CM6 concatène les données train/test pour une démonstration générative : ce traitement ne doit pas être repris dans votre évaluation de classification, qui conserve correctement un test distinct.

## 9. Travail restant, par priorité

### P0 — Indispensable pour un rapport complet et fidèle

| Action | Livrable attendu | Réentraînement nécessaire ? |
|---|---|---|
| Rédiger les sections encore vides | Résumé, introduction, méthode, architectures, baseline, conclusion | Non |
| Décrire le protocole exact | 100 / 59 900 / 10 000 ; graines ; absence de validation ; budget de mises à jour | Non |
| Compléter la comparaison article/code | Tableau des adaptations, dont 8 × 8 → 7 × 7 et validation | Non |
| Réviser les conclusions excessives | Effets confondus, limites des entropies, hypothèses d'erreurs explicites | Non |
| Vérifier les chiffres sans traces | Retrouver l'essai 85,2 %, la simulation et les informations matérielles, ou les retirer | Non si retirés ; ne pas reconstituer artificiellement leur histoire |
| Décrire correctement `H_fake` | Mesure issue du pas G, ou collecte séparée future | Non pour expliquer l'existant |
| Associer les résultats à leur provenance | Tableau des graines/réglages/commit et versions disponibles | Non |
| Relire bibliographie et annexes | Citations dans le texte, commentaires compréhensibles, auteurs/date vérifiés | Non |
| Compiler et inspecter le rapport final | Aucune section vide, équation incomplète, référence manquante ou figure illisible | Non |
| Respecter la contrainte sur le code | Corrections de code effectuées et comprises par les étudiants | Sans objet |

### P1 — Diagnostics fortement utiles, surtout pour étayer la discussion

1. **Récupérer ou recalculer les matrices de confusion** des trois exécutions faibles `(0,3)`, `(1,4)`, `(2,5)` et d'une exécution forte, par exemple `(0,5)`. Une comparaison avec la baseline correspondante permettrait de localiser l'amélioration. Conserver aussi quelques exemples d'erreurs. Sans poids, une relance sera nécessaire ; l'identité numérique avec les scores historiques n'est pas garantie si l'environnement diffère.
2. **Tracer les pertes existantes à partir des journaux** : baseline à intervalles de 100 cycles, CatGAN à chaque époque pour D, G et CE. Cela ne demande aucun entraînement. Ne pas tracer une accuracy CatGAN par époque : elle n'a pas été enregistrée.
3. **Montrer la dispersion des neuf scores**, par exemple avec les points individuels ou les gains appariés, plutôt qu'avec les seules barres de moyenne. Les tableaux actuels contiennent déjà cette information ; une nouvelle figure est une amélioration de lecture.
4. **Archiver les sorties de toute relance utile** : configuration, graines, poids finaux ou prédictions, versions et journaux. Réutiliser les données dans Assets et séparer les sorties des expériences historiques.

Ces diagnostics sont recommandés, mais la consigne ne les impose pas tous. S'ils ne peuvent pas être obtenus, une discussion honnête qui renonce aux explications non vérifiées reste possible.

### P2 — Facultatif, seulement si le groupe veut étudier un mécanisme précis

- Comparer deux budgets d'entraînement fixés avant les expériences, sans sélectionner la durée sur le test.
- Tester séparément l'effet du bruit ou du générateur, avec une seule variable changée et un protocole d'évaluation défini à l'avance.
- Rapprocher le budget d'optimisation de la baseline et de CatGAN pour limiter ce facteur de confusion.
- Ajouter une illustration de filtres ou d'activations pour faire le lien avec CM2 ; elle n'explique pas à elle seule les erreurs.
- Approfondir les détails originaux comme l'annexe D ou SMORMS3 uniquement si cela reste maîtrisé. Leur ajout n'est pas nécessaire pour terminer ce projet et introduirait du code supplémentaire.

Toute nouvelle sélection d'hyperparamètres demande une réflexion sur la validation et le **budget total de 100 étiquettes**. Ajouter un grand ensemble de validation étiqueté sans le déclarer changerait le problème. Garder les réglages actuels, présenter leurs limites et terminer le rapport est une option suffisante.

## 10. Dossier à réunir avant la rédaction finale

| Élément à avoir sous la main | Disponible ? | Source / complément |
|---|---|---|
| Consignes et périmètre exact | Oui | `consigne-projet` et `AGENTS.md` |
| Explication des objectifs et signes | Oui pour la base ; texte du rapport manquant | Article p.4–6, annexe B et section 3.5 de ce bilan |
| Tableau des architectures réellement utilisées | Oui dans le code et ce bilan | À insérer dans le rapport, adaptations explicites |
| Protocole et tableau des réglages | Oui | Code, README, sections 3.3–3.4 |
| Résultats exacts et comparaison appariée | Oui | Trois JSON, logs et section 3.6 |
| Courbes des entropies et images générées | Oui | `figures/` ; préciser leurs limites |
| Courbes des pertes | Données déjà disponibles | À extraire des logs si retenues |
| Confusions et exemples d'erreurs | Non | Récupération des poids/prédictions ou relances diagnostiques |
| Versions originales, matériel et durée précise | Partiellement | Informations à récupérer auprès du groupe ; horodatages des logs |
| Traces des essais et de la simulation cités | Non retrouvées | Retrouver les preuves ou supprimer les chiffres |
| Bibliographie | Oui, à intégrer au texte | Six références dans le LaTeX ; cours à citer selon usage |
| Code commenté en annexe | Oui | Six inclusions LaTeX, à relire humainement |

Ordre de rédaction conseillé : **données/protocole → architectures et objectifs → baseline → résultats révisés → discussion des limites → introduction/conclusion/résumé**. Le README contient déjà une grande partie de la matière factuelle, à expliquer et citer plutôt qu'à recopier sans contrôle.

### Critères de fin

- [ ] Le code remis est rédigé et maîtrisé par les étudiants, conformément à la consigne ; aucune génération supplémentaire de l'implémentation n'est introduite pour finaliser le travail.
- [ ] Toutes les sections du rapport sont rédigées en français ; les équations et tableaux sont complets.
- [ ] Chaque chiffre présenté comme résultat personnel est relié à une trace conservée.
- [ ] Les 9 exécutions sont décrites comme 3 tirages × 3 graines, avec leurs échecs et leur dispersion.
- [ ] Les différences avec l'article sont toutes explicites ; aucun score RotNet n'est utilisé comme comparaison directe.
- [ ] Les causes non vérifiées restent des hypothèses ; l'absence de matrices de confusion est résolue ou assumée.
- [ ] Le rôle du test, les essais préliminaires et l'absence de validation sont expliqués sans prétention excessive.
- [ ] L'environnement disponible est documenté et les résultats historiques sont préservés.
- [ ] Le PDF final a été relu visuellement, avec références, figures et annexes accessibles.

**État final de l'audit :** socle expérimental exploitable, résultats principaux cohérents, rapport à compléter et à rendre plus prudent sur ses interprétations. La priorité est la fidélité de la description et la traçabilité, avant l'ajout de nouvelles méthodes.
