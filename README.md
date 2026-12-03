# Génération d'Images par Modèles Génératifs Profonds : VAE & DCGAN

**Master 2 Vision et Machine Intelligente (VMI) — Université Paris Cité**  
**UE :** Multi-modalité et IA générative (`IFLCE055`)  
**Auteur :** Fallou Diouf  
**Encadrant :** Pr Sylvain Lobry (LIPADE / Équipe SIP)

---

## 1. Présentation du projet

Ce dépôt contient l'implémentation PyTorch, les expérimentations paramétriques et le rapport d'analyse comparative entre deux familles de modèles génératifs profonds entraînés sur le jeu de données **Pokémon Sprites** ($3 \times 64 \times 64$ pixels, normalisés dans $[-1, 1]$) :

1. **Autoencodeurs Variationnels ($\beta$-VAE) :** Architectures convolutives `ConvVAE` et `ConvVAE_BN` (avec `BatchNorm2d`), optimisées via la borne inférieure variationnelle négative ($-\text{ELBO} = \text{MSE} + \beta D_{\text{KL}}$).
2. **Deep Convolutional GAN (DCGAN) :** Architecture adversariale symétrique sans couches denses (`n_G = n_D = 64`), optimisée par entropie croisée binaire avec logits (`BCEWithLogitsLoss`), testant l'impact du taux d'apprentissage et du *One-Sided Label Smoothing*.

---

## 2. Structure du dépôt

```text
Lab-Generative-Models/
├── Lab_VAE_GAN.ipynb                  # Notebook principal complété (code, courbes et analyses)
├── main.tex                           # Source LaTeX du rapport d'expériences
├── README.md                          # Documentation du projet
└── results/
    ├── logopariscite.png              # Logo académique
    ├── vae/
    │   ├── VAE_Exp1_Baseline/         # latent_dim=128, beta=1.0, 30 époques
    │   ├── VAE_Exp2_Latent16/         # latent_dim=16, beta=1.0, 30 époques
    │   ├── VAE_Exp3_Beta5/            # latent_dim=128, beta=5.0, 30 époques
    │   └── VAE_Exp4_BN_Cap64/         # ConvVAE_BN (64 canaux), latent_dim=128, 40 époques
    └── gan/
        ├── GAN_Exp1_Baseline/         # lr=2e-4, latent_dim=100, 50 époques
        ├── GAN_Exp2_HighLR/           # lr=1e-3, latent_dim=100, 50 époques
        └── GAN_Exp4_LabelSmooth_Lat64/# label=0.9, latent_dim=64, 60 époques
```

---

## 3. Synthèse des résultats expérimentaux

### 3.1 Autoencodeurs Variationnels (VAE)

| Expérience | Architecture | `latent_dim` | $\beta$ | Époques | Total Loss | Recon Loss (MSE) | KL Divergence | Observation principale |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`VAE_Exp1_Baseline`** | `ConvVAE` (32) | 128 | 1.0 | 30 | 660.01 | 504.62 | 155.39 | Référence stable ; reconstructions fidèles mais lissées. |
| **`VAE_Exp2_Latent16`** | `ConvVAE` (32) | 16 | 1.0 | 30 | 835.15 | 778.50 | 56.65 | Goulot trop étroit (+54,3 % de MSE) : perte des détails. |
| **`VAE_Exp3_Beta5`** | `ConvVAE` (32) | 128 | 5.0 | 30 | 1005.19 | 699.94 | 61.05 | **Meilleure génération aléatoire VAE** (-60,7 % de KL). |
| **`VAE_Exp4_BN_Cap64`** | `ConvVAE_BN` (64) | 128 | 1.0 | 40 | **532.35** | **357.29** | 175.06 | **Meilleure reconstruction VAE** (-29,2 % de MSE). |

### 3.2 Deep Convolutional GAN (DCGAN)

| Expérience | `latent_dim` | `lr` (Adam) | `real_label` | Époques | Loss D finale | Loss G finale | Observation principale |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`GAN_Exp1_Baseline`** | 100 | `2e-4` | 1.0 | 50 | 0.028 | 6.003 | **Meilleur rendu visuel :** contours noirs nets, fond blanc propre. |
| **`GAN_Exp2_HighLR`** | 100 | `1e-3` | 1.0 | 50 | 0.010 | 7.631 | Instabilité adversariale : saturation de $D$ et fond gris terne. |
| **`GAN_Exp4_LabelSmooth_Lat64`** | 64 | `2e-4` | 0.9 | 60 | **0.596** | **4.082** | **Meilleure stabilité :** équilibre optimal des pertes sans saturation. |

---

## 4. Conclusion comparative

* **VAE :** Convergence monotone et espace latent continu permettant la reconstruction et l'interpolation. Le compromis $\beta$ et l'ajout de `BatchNorm2d` améliorent nettement la qualité, mais la perte quadratique (MSE) lisse les contours nets du pixel-art.
* **DCGAN :** Supérieur pour la création pure de nouveaux sprites grâce à la perte adversariale qui préserve les hautes fréquences et les contours sombres, à condition de réguler la confiance du discriminateur (`lr = 2e-4` ou *label smoothing* à `0.9`).

---

## 5. Installation et exécution

```bash
git clone https://github.com/Fallou-Diouf/Lab-Generative-Models.git
cd Lab-Generative-Models
pip install torch torchvision matplotlib pillow
jupyter notebook Lab_VAE_GAN.ipynb
```