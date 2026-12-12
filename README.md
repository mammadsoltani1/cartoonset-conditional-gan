# CartoonSet Conditional GAN

A conditional GAN that generates 64x64 cartoon faces from the CartoonSet100k dataset. You give it attributes like hair, glasses and skin color, and it draws a face with them.

## Model

- Generator: ResNet blocks, with the attributes passed into every layer
- Discriminator: ResNet blocks with spectral normalization and a projection layer for the attributes
- Hinge loss, mixed precision, and an EMA copy of the generator for the final images

## How to run

1. Import `cartoonSet.ipynb` into Kaggle.
2. Add the `cartoonset100k` dataset.
3. Turn on a GPU and internet.
4. Run all cells.

Training stops after 4 hours (`TRAIN_MINUTES`). To continue training, attach the `checkpoint.pt` from an earlier run as input and set `RESUME_FROM` to its path.

## Files

- `cartoonSet.ipynb`: the notebook, with outputs
- `best_generator.pt`: the generator weights with the best FID
- `file.zip`: 2000 generated images

`checkpoint.pt` is not in the repo because it is over GitHub's 100 MB limit.

## Evaluation

- FID
- LPIPS diversity
- Discriminator confusion matrix
- Sample grids

## Results

Trained for 43 epochs (about 4 hours) on a Kaggle GPU.

| Metric | Value |
| --- | --- |
| FID (10k generated vs 10k real) | 14.41 |
| FID (2000 saved images) | 20.48 |
| LPIPS diversity, generated | 0.2357 |
| LPIPS diversity, real | 0.2299 |
| Discriminator accuracy | 0.719 |

The FID of the 2000 saved images is higher partly because FID goes up with fewer samples. 2000 real images score 3.40 against the real set, so that is the best possible at this size.

FID was still going down when training stopped, so training longer should improve it.
