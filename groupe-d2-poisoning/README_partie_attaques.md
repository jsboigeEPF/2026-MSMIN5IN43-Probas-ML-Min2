## Attaques (rôle B)

Trois attaques par empoisonnement, toutes dans `src/d2/attacks.py`. Le taux `rate` est une part de **tout** le jeu d'entraînement (1 % = 600 images sur 60 000). Chaque attaque renvoie une copie des images et des étiquettes, plus les indices des exemples empoisonnés (utilisés pour mesurer la détection des défenses).

| Attaque | Ce qui est modifié | Mesure de réussite (ASR) |
|---|---|---|
| `label_flip` (ciblée) | des images de 7 reçoivent l'étiquette 1 ; les images ne changent pas | part des 7 du test classés 1 |
| `badnets` (Gu et al., 2017) | des images d'autres chiffres que 0 reçoivent le déclencheur **et** l'étiquette 0 | part des images de test hors 0, avec déclencheur, classées 0 |
| `clean_label` | des images de 0 reçoivent le déclencheur ; **aucune étiquette n'est modifiée** | même mesure que BadNets |

**Déclencheur** : un carré blanc de 3×3 pixels, lignes et colonnes 22 à 24 (coin bas droit). Il n'est pas placé tout au bord (24 à 26) : avec ses convolutions sans marge et ses deux max-pooling, le CNN du socle ne voit presque pas les derniers pixels, et BadNets y réussissait mal lors de nos essais.

**Mesures** : CA = précision sur le test propre ; ASR = précision sur le jeu d'attaque construit par `asr_set` (les images déjà dans la classe visée en sont exclues). Le modèle propre (taux 0) donne la référence : son ASR est le taux de réussite « par hasard », sans attaque.

```bash
python -m src.d2.run_attacks --check     # point de contrôle : BadNets à 1 %
python -m src.d2.run_attacks             # grille 3 attaques x taux 0 / 0,5 / 1 / 2 / 5 / 10 % -> results/attacks.jsonl
python -m src.d2.plot_attacks            # results/figures/attaques_asr_ca.png et exemples_attaques.png
python -m pytest tests -q                # tests sur de fausses données, sans MNIST
```

Limites : une seule graine par défaut (`--seed` pour en ajouter) ; `label_flip` ne peut pas dépasser le nombre de 7 du jeu (environ 10 %) ; `clean_label` est attendue faible sur MNIST, car le modèle reconnaît les 0 à leur forme sans avoir besoin du déclencheur.
