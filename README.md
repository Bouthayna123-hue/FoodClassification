# Classification d’images alimentaires avec VGG16

Projet de Vision par Ordinateur Avancée, 3e année cycle ingénieur (Génie Logiciel), ISSAT Sousse, 2026–2027.

**Auteurs :** Bouthaina Jenzeri · [Binôme éventuel]

## Objectif

Reconnaître 5 types de plats à partir d’une photo : `pizza`, `hamburger`, `sushi`, `french_fries`, `ice_cream`, par transfer learning avec VGG16 pré-entraîné sur ImageNet.

## Contenu

- `VGG16_Food_Classification.ipynb` : préparation, entraînement, évaluation et prédiction
- `Presentation_VGG16_Food_Classification.pptx` : support de soutenance
- `README.md`

## Dataset

[Food-101](https://www.tensorflow.org/datasets/catalog/food101), chargé avec `tensorflow_datasets` (environ 5 Go au premier téléchargement).

| Ensemble | Images par classe | Total |
|---|---|---|
| Entraînement | 100 | 500 |
| Validation | 25 | 125 |
| Test | 50 | 250 |

## Modèle

Image 128×128 → `preprocess_input` → VGG16 sans tête → GlobalAveragePooling2D → Dense(256, ReLU) → Dropout(0,4) → Dense(5, softmax)

- Augmentation (entraînement seulement) : flip horizontal, rotation, zoom
- Phase 1 : base gelée, Adam 1e-4, 5 époques
- Phase 2 : fine-tuning du bloc 5, Adam 1e-5, 5 époques
- Batch 16, EarlyStopping et ReduceLROnPlateau

## Exécution

1. Ouvrir le notebook dans Google Colab (un GPU est conseillé ; nos résultats ont été obtenus sur CPU).
2. Exécuter les cellules dans l’ordre. La cellule d’installation ajoute `importlib_resources`.
3. À la cellule de prédiction, importer une photo de plat.
4. Le modèle est enregistré sous `vgg16_food_classifier.keras`.

Environnement utilisé : TensorFlow 2.21.0, avec tensorflow-datasets, NumPy, Matplotlib, scikit-learn et Pillow.

## Résultats (jeu de test)

| Modèle | Accuracy | Perte |
|---|---|---|
| Base gelée | 66,80 % | 2,16 |
| Après fine-tuning | **78,80 %** | 0,73 |

## Difficultés

- La configuration initiale (224×224, batch 32, 10 époques, 600 / 150 / 250 images par classe) était trop longue : l’entraînement a été interrompu. Les paramètres ont été réduits.
- Keras affiche l’avertissement « Your input ran out of data » à la première époque de chaque phase ; les époques se terminent malgré tout.

## Limites et perspectives

- Peu d’images et résolution réduite.
- Une image hors des 5 classes est quand même attribuée à l’une d’elles.
- Pistes : plus de données, GPU, comparaison avec EfficientNet.

## Références

- Simonyan & Zisserman, *Very Deep Convolutional Networks for Large-Scale Image Recognition*, ICLR 2015
- Bossard, Guillaumin & Van Gool, *Food-101 – Mining Discriminative Components with Random Forests*, ECCV 2014
