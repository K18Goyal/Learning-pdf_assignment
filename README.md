# Learning Probability Density Function using GAN

**Name:** Khushi
**Roll Number:** 102303610

---

## 1. Objective

The aim of this assignment is to train a Generative Adversarial Network (GAN) to learn the underlying probability density function of a real-world dataset — without assuming any fixed parametric form for the distribution. The model should learn the shape of the data purely from examples.

I used NO2 concentration values from the India Air Quality dataset, applied a nonlinear transformation to them, and then trained a GAN to replicate the resulting distribution.

---

## 2. Dataset Description

- **Dataset:** India Air Quality Dataset
- **Feature used:** NO2 (Nitrogen Dioxide) concentration
- **Source:** Contains air quality readings recorded across various Indian cities over multiple years
- **Preprocessing:** Missing/null values were dropped. The raw NO2 values were then passed through a custom nonlinear transformation before being used for training.

---

## 3. Transformation Parameters

The raw NO2 values were transformed using the following formula:

```
z = x + a_r * sin(b_r * x)
```

The parameters `a_r` and `b_r` are derived from the roll number **r = 102303610**:

| Parameter | Formula | Calculation | Value |
|-----------|---------|-------------|-------|
| `a_r` | 0.5 × (r mod 7) | 0.5 × (102303610 mod 7) = 0.5 × 1 | **0.5** |
| `b_r` | 0.3 × (r mod 5 + 1) | 0.3 × (102303610 mod 5 + 1) = 0.3 × 1 | **0.3** |

So the transformation used is:

```
z = x + 0.5 * sin(0.3 * x)
```

This adds a sinusoidal warp to the original distribution, making it more irregular and non-Gaussian — which is a more realistic test for what the GAN can learn.

---

## 4. GAN Architecture

### Generator
| Component | Details |
|-----------|---------|
| Input | 5D Gaussian noise — sampled from N(0, 1) |
| Hidden Layer 1 | 16 neurons, ReLU activation |
| Hidden Layer 2 | 16 neurons, ReLU activation |
| Output | 1D scalar (generated sample) |

### Discriminator
| Component | Details |
|-----------|---------|
| Input | 1D scalar value (real or generated) |
| Hidden Layer 1 | 16 neurons, LeakyReLU activation |
| Hidden Layer 2 | 16 neurons, LeakyReLU activation |
| Output | Single probability via Sigmoid |

LeakyReLU in the discriminator helps prevent dying neurons, especially during the early training phase when the discriminator tends to become overconfident.

---

## 5. Training Details

| Hyperparameter | Value |
|----------------|-------|
| Optimizer | Adam |
| Learning Rate | 0.0002 |
| Epochs | 3000 |
| Loss Function | Binary Cross-Entropy |
| Noise Input Dimension | 5 |
| Batch Source | Real transformed NO2 samples |

Both the generator and discriminator were trained alternately in each epoch — standard GAN training procedure.

---

## 6. PDF Estimation Method

After training, **10,000 samples** were drawn from the trained generator and used to estimate the learned distribution using two non-parametric methods:

- **Histogram (density normalized):** Gives a binned view of the generated distribution. Quick to compute and easy to interpret visually.
- **Kernel Density Estimation (KDE):** Produces a smooth continuous density curve using a Gaussian kernel (`scipy.stats.gaussian_kde`). Better for comparing against the real data distribution.

No parametric distribution — Gaussian, Gamma, or otherwise — was assumed at any point. The GAN was left to figure out the shape entirely on its own.

---

## 7. Results

### PDF via Histogram

![PDF Histogram](pdf_histogram.png)

### Real vs Generated Distribution

![Real vs Generated](real_vs_generated.png)

### PDF via KDE

![PDF KDE](pdf_kde.png)

---

## 8. Observations

### Mode Coverage
The GAN covered the primary mode of the transformed NO2 distribution well. The bulk of the generated samples fell in the right range. Tail regions were slightly underrepresented, which is fairly typical for small networks on skewed data.

### Training Stability
Training was relatively stable throughout the 3000 epochs. The generator and discriminator losses showed the usual oscillation in the first few hundred epochs before gradually settling into a rough equilibrium. No mode collapse was observed — the output samples remained varied and didn't all cluster at a single value.

### Quality of Generated Distribution
The KDE curves for real and generated samples matched closely, especially around the central region of the distribution. The histogram comparison also showed a consistent shape match. The sinusoidal transformation added some asymmetry to the distribution, and the GAN was able to pick that up without any explicit guidance about the transformation.

---

## 9. Files Included

```
.
├── README.md                    # This file
├── gan_train.py                 # GAN model definition and training loop
├── preprocess.py                # Data loading, NO2 extraction, transformation
├── estimate_pdf.py              # Sample generation, histogram + KDE plotting
├── pdf_histogram.png            # Histogram of generated samples
├── real_vs_generated.png        # Overlay of real and generated distributions
├── pdf_kde.png                  # KDE plot of generated PDF
└── data/
    └── india_air_quality.csv    # Raw dataset
```

---

> Plots are saved automatically at the end of training. Since no fixed random seed is set, results may vary slightly across runs, but the overall distribution shape and quality should remain consistent.
