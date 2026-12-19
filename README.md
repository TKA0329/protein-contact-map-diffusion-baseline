# Contact Map Diffusion (Baseline)

A protein's 3D shape can be written in a way that is similar to an image: a 64×64 grid where the pixel at (i, j) corresponds to the the distance in Ångströms between residue *i* and residue *j* - a distance map (Figure 2). The brightest diagonal line refers to the distance of a residue with itself, which is always zero. Along the diagonal is the neighbouring residues, which are always ~3.8 Å apart. There can also be off-diagonal patterns. Bright patches *away* from the diagonal are contacts: parts of the chain that are far apart in sequence but fold back and touch. Dark regions are pairs that never come close. Metric MDS converts a distance map back into 3D coordinates, giving an approximate Cα backbone trace (Figure 3) that should resemble the real structure (Figure 1).

This project explores whether an image-generation model can learn to produce
physically plausible versions of those distance maps. A Stable Diffusion UNet was
adapted to one channel and trained from scratch on PDB structures. 

| Structure (PDB 1PGA) | Distance map | MDS reconstruction |
|:---:|:---:|:---:|
| Figure 1 ![structure](images/pdb_00001pga_assembly-1.jpeg) | Figure 2 ![map](images/gen_map_1PGA.png) | Figure 3 ![mds](images/MDS_recon_1PGA.png) |

Structure image: PDB [1PGA (B1 domain of streptococcal protein G)](https://www.rcsb.org/structure/1PGA), from the RCSB PDB (rcsb.org)


## Pipeline

This is an end-to-end PyTorch pipeline that trains a denoising diffusion model (DDPM-style) on protein Cα distance maps. The UNet learns to predict the noise added to a map at a random timestep, and sampling then removes noise step by step to generate new maps. The pipeline then reconstructs a 3D Cα trace from a generated map using metric MDS. 
 
```
PDB IDs → Cα coordinates → pairwise distance matrix -> 
               ESM-2 Embeddings (conditional model) -> clip + normalise → 64×64 window taken
        → UNet DDPM (noise prediction) → DDPM sampling → rescale to Å → MDS → 3D Cα trace
```
 
1. **Preprocessing**: downloads structures with Biopython, takes the first chain, extracts one Cα per standard residue, and computes the L×L Euclidean distance matrix. The distances are clipped at 40 Å and scaled to [-1, 1], and the maps are randomly cropped to 64×64 if longer, or padded (only in the small dataset with 10 proteins in `versions`) if shorter, using a value (`-2.0`) that can't occur in real data.
2. **Model**: a UNet with residual blocks, self-attention, and sinusoidal time embeddings, adapted from a from-scratch Stable Diffusion implementation (**[https://github.com/hkproj/pytorch-stable-diffusion]**). The input and output are changed to a single channel instead, and cross-attention takes a zero dummy context for the unconditional model. It takes an embedding of shape (64, 480) obtained from the pre-trained weights of the 35-million parameter ESM-2 model for the conditional model. 
3. **Training**: noise-prediction objective. The loss is a **masked MSE** computed only over real (non-padded) entries, so the constant padding region doesn't dilute the loss or make it look better than it is. 
4. **Sampling** (`ddpm.py`, `sample.py`): DDPM ancestral sampling with 50 inference steps. The output is then rescaled to 0–40 Å. It is capped at 40 Å because distances beyond this mean the residues are not interacting much and it introduces unnecessary noise. It also allows normalisation to [−1, 1]. 
5. **Reconstruction**: the generated map is symmetrised, and embedded in 3D with metric MDS.


## What works
 
- Data preprocessing from PDB IDs to fixed-size, normalised maps. 
- Training loop with masked MSE that is padding-aware 
- DDPM noise schedule, forward noising and reverse sampling
- Distance map → 3D Cα trace via MDS (verified on real maps from the dataset)

## Pipeline choices

### 1. Cropping in the Dataset, not in preprocessing

`crop_or_pad` is implemented inside `Dataset.__getitem__` rather than once during preprocessing.
Preprocessing stores the full L×L distance matrix, and a random 64×64 window is taken
each time a structure is sampled.

This matters because the alternative only gives one window per structure for the entirety of training. For example, a 131-residue protein contains 68 distinct windows, so cropping on the
fly turns ~100 stored matrices into roughly 8,000 distinct training views.

It is a form of augmentation and not new data — overlapping crops of the same protein are highly
correlated, and proteins at exactly `TARGET_SIZE` residues gain nothing. However, it stops
the model memorising a fixed set of images.

### 2. No augmentation on the validation set

`ContactMapDataset(..., augment=False)` disables both the random crop offset and the
sequence-reversal flip, so validation samples are deterministic. This is important because without this, the validation loss can oscillate a lot between epochs because the windows changed regularly, and not because the model did.

When there were 10 structures with short proteins (less than `target_size`), the flip is applied *before* padding. This is because reversing residue order is a transformation of the protein and padding is a storage convention. Flipping the padded array instead would move the sentinel region from the bottom-right corner to the top-left on half of all samples, giving the model two inconsistent layouts to learn. This is not a problem anymore with the larger dataset (~101 proteins) because the structures are filtered to be at least 64 amino acids long during preprocessing. 

### 3. Fused attention instead of removing attention

Training at `batch_size=8` ran out of memory inside the attention softmax. The failing
allocation was exactly 2.00 GiB:

```
8 (batch) × 4 (heads) × 4096 × 4096 × 4 bytes = 2.00 GiB
```

At full 64×64 resolution, attention runs over 4,096 tokens (one per residue pair). 

At first I thought of dropping the attention above 16×16 resolution, but this seemed to be problematic. Convolutions are local, so no 3×3 kernel can relate
`m[5,60]` to `m[60,5]`: they sit 55 pixels apart in both axes. Convolutions are also
translation-equivariant, so they have no notion of the diagonal as a reflection axis.
Attention at 16×16 or 8×8 can still relate those regions, but each token there pools a
4×4 or 8×8 block of residue pairs(4x4 or 8x8 residues aggregated into 1 vector), so the model would learn block-level symmetry rather than element-wise `m[i,j] == m[j,i]`.

Instead I replaced the manual `q @ k.T` → softmax → `@ v` with
`F.scaled_dot_product_attention`, which computes scores in tiles and never materialises
the full matrix. Attention memory per layer dropped from gigabytes to tens of megabytes,
so full-resolution attention could be kept. Measured mean asymmetry fell from 9.11 Å at
initialisation to 2.46 Å at epoch 450, which is the symmetry constraint being learned.

### 4. Masked loss over `nn.MSELoss`

Before scaling up, with only 10 structures in the unconditional model, proteins shorter than `TARGET_SIZE` are padded with a sentinel value. Including those
pixels in the loss would mean a large share of the reported error came from predicting
a constant, making it hard to tell whether the model was learning real structure.

```python
mask = (x != PAD_VALUE).float()
sq_err = (predicted_noise - true_noise) ** 2
loss = (sq_err * mask).sum() / mask.sum()   # padded entries contribute zero
```

Normalising by `mask.sum()` rather than taking a plain mean keeps short and long
proteins equally weighted; otherwise a short protein contributes a smaller loss simply
because fewer of its pixels count.

**The potential problem with this, in the initial run.** Masking sets the gradient from padded pixels
to exactly zero. In the first 10-structure dataset, only three proteins were longer
than 64 residues, so only three supplied any gradient to the further region of the window.

The weights themselves are shared — the UNet is convolutional, so no parameter goes
untrained. What was uneven was the amount of evidence about what belongs at those
positions. Convolutions infer absolute position from zero-padding at the image borders,
so the network can behave differently near edges, and for positions beyond index ~46 it
was learning that behaviour from three proteins rather than eight. `SelfAttention` has
no positional encoding, so all positional information reaches the model through the
convolutional path.

**Resolved when scaling up.** The expanded dataset filters on
`len(ca_coords) >= TARGET_SIZE`, keeping 101 of 124 candidate structures with a minimum
length of 64 residues. Every crop is now a full 64×64 window, so some parts are no longer under-supervised.

### 5. Clustered sequences before train/test split to avoid leakage 
Did a random split between train and test data but realised some proteins could be similar so the structures are aligned (Gap Penalty: open gap score = -10, extend gap score = -0.5; BLOSUM62 scores for amino acid substitutions) and clustered using Union Find before being split. When split, the proteins in the same group are moved together into either train or test. The fold can be conserved well below the identity level where sequences look similar, so a low threshold is needed to catch homologues, and 0.40 is a conservative treshold. 

### 6. Embeddings applied to the full sequence before cropping the embeddings in conditional model
Why? ESM is a transformer with full self-attention across the chain, so the vector for residue 100 is computed by attending to every other residue in the protein. Long-range dependencies learned from sequence statistics, which correlate with structural contacts, are therefore encoded in each residue's representation. For example, if residues 150–200 form a sheet that pairs with residue 100, that is represented in residue 100's vector. Cropping afterwards enables those vectors to retain that context, and cropping the sequence first causes residue 100 to only ever see the 63 neighbours in the fragment, producing different numbers.

Not using flipping as an augmentation. Why? The order matters, and real chains have a direction (N->C). Each ESM embedding encodes its sequence context in the forward direction. A flipped embedding is not the embedding of the reversed sequence. 

### 7. No CFG. 
Initially wanted to include CFG by the addition of a Null Context. However, as CFG amplifies the difference between conditional and unconditional predictions, and since the conditioning might not have carried measurable signal at this dataset size (explained above), there is nothing for CFG to amplify.

### Scaling down the model from the original Stable Diffusion (SD) code. 
SD uses 320 / 640 / 1280 at the three resolution levels, and my model uses 64 / 128 / 256. My model also uses one input and output channel instead of four, a 64-dimensional time embedding instead of 320, and context width 480 (ESM-2 35M) rather than 768 (CLIP).

## Results (Generated Maps)
### Unconditional

Unconditional generated map, epoch 400
![Unconditional generated map, epoch 400](images/400epochs_uncond.png)

Table 1: *Single sample per unconditional model at 50 sampling steps*
| Metric | Value |
|---|---:|
| Epoch | 400 |
| Train Loss | 0.0214 |
| Test Loss | 0.0230 |
| Diagonal | 1.23 Å |
| Mean Asymmetry | 1.72 Å |
| Neighbour Cα Distance (mean) | 4.5 Å |
| Neighbour Cα Distance (range) | 4.0–4.9 Å |
| Radius of Gyration | 15.5 Å |
| Distance at Offset 5 | 9.6 ± 1.0 Å |
| Distance at Offset 10 | 15.4 ± 2.0 Å |
| Distance at Offset 20 | 24.5 ± 5.1 Å |

### Conditional 
#### General at the 400th Epoch

Conditional generated map, epoch 400
![Conditional generated map, epoch 400](images/400epochs_cond.png)

Table 2: *Single sample per conditional model at 50 sampling steps*
| Metric | Value |
|---|---:|
| Epoch | 400 |
| Train Loss | 0.0212 |
| Test Loss | 0.0233 |
| Diagonal | 0.19 Å |
| Mean Asymmetry | 1.54 Å |
| Neighbour Cα Distance (mean) | 3.9 Å |
| Neighbour Cα Distance (range) | 3.5–4.5 Å |
| Radius of Gyration | 15.9 Å |
| Distance at Offset 5 | 8.7 ± 0.6 Å |
| Distance at Offset 10 | 14.4 ± 1.5 Å |
| Distance at Offset 20 | 24.1 ± 4.9 Å |
| MAE vs True | 4.73 Å |

#### CAHS1 

[Tardigrade CAHS1 from Paramacrobiotus richtersi](https://www.uniprot.org/uniprotkb/P0CU51/entry) generated map
![Tardigrade CAHS 107838 from Paramacrobiotus richtersi generated map](images/tardCAHS_cond.png)

Table 3: *Single sample per conditional model at 200 sampling steps*
| Metric | Value |
|---|---:|
| Diagonal | 1.24 Å |
| Mean Asymmetry | 2.07 Å |
| Neighbour Cα Distance (mean) | 4.5 Å |
| Neighbour Cα Distance (range) | 3.9–5.1 Å |
| MAE vs True | 10.52 Å |
| True Distance at Offset 20 | 30.2 Å |
| Model Distance at Offset 20 | 20.3 Å |

From the image, it can be seen that there is a narrow band widening linearly away from the diagonal, and it is dark everywhere else, indicating the absense of an off-diagonal structure, implying that it is a straight extended helix and no part of the chain folds back onto any other part. This shows that the generated map is a globule, with off-diagonal patches where the model has put two stretches of chain in contact. This makes sense because every 64-residue window in its training set, which consists of globular crystal structures, is compact, and it has never been trained on a straight extended helix that keeps going. 

## Future work and Limitations
1. Quantitative evaluation of each model and the comparison between both models 
This is currently incomplete. The current metrics come from single samples during training at 50 sampling steps. Hence, multi-seed evaluation at ≥100 steps, and a control for whether the sequence conditioning carries information, are planned. Based on the MAE vs True score during training for the conditional model, there might be a possibility that the condition is being ignored, which needs to be explored further. This is because the loss the model can reach by producing a good generic map might be almost as low as what it could reach by using the condition, so gradient descent has little incentive to learn the harder mapping. 

2. Evaluate model with more steps
Why more steps helps: During training, the reverse process is a sequence of small Gaussian updates. Each `sampler.step` does: predict x₀ from the current noisy latent, then take a step toward it. The maths behind that update is only a good approximation when the step is small: jumping 999 → 980 approximates twenty steps with one Gaussian move, which introduces discretisation error. It's the same idea as Euler integration: smaller steps, less error.
The model can denoise at any t, but what it predicts at high t is necessarily blurry. At t = 999 the input is almost pure noise, so the best possible estimate of x₀ is close to the average of all training maps. If a big jump is taken from there, one commits hard to that average. With small steps, the model re-evaluates after each small amount of noise is removed, and the sample can progressively commit to one specific structure rather than staying near the mean.

3. Why the conditional model's result for epoch 450 is exceptionally bad: 
The model can be great at the task it was trained on, and sampling asks it to 
operate on inputs it never saw. If one prediction is a bit off, the next input drifts a bit further from the training distribution, the next prediction is worse, and the error compounds. 
That's why loss can be flat at 0.0211 while the samples are bad. Moving forward: save model every checkpoint. Sample-quality metrics rather than training loss should be reported instead. Loss implies one-step denoising, and nothing about whether a 50-step chain can stay consistent and good. 

4. No length conditioning.
The model always generates a full 64×64 map, and nothing tells it the protein length.

5. Generated maps aren't guaranteed to be valid distance matrices
Therefore, MDS traces from samples are noisy. MDS can't tell a structure from its mirror image.

## Usage
 
```bash
pip install torch numpy biopython scikit-learn matplotlib tqdm fair-esm
 
# then run the training and sampling notebook: [Unconditional.ipynb or conditional.ipynb]
```
Note: The `versions (10 structures)` folder contains notebooks for training on just the 10 proteins unconditionally. 
`conditional.ipynb` and `Unconditional.ipynb` are notebooks for models trained on 101 proteins.  

## Acknowledgements
 
- UNet / attention / DDPM structure adapted from **[(https://github.com/hkproj/pytorch-stable-diffusion)]**
- DDPM: Ho et al., 2020, https://arxiv.org/abs/2006.11239
- Structures from the RCSB Protein Data Bank

