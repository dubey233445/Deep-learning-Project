# DCGAN Face Generator (CelebA)

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-DCGAN-EE4C2C?logo=pytorch&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-CelebA-2EA44F)
![Status](https://img.shields.io/badge/Project-Completed-0A7EA4)

A compact Deep Convolutional GAN project that learns the CelebA face distribution and generates realistic 64x64 synthetic faces from random noise.

## Highlights

- End-to-end notebook workflow: data download, preprocessing, training, evaluation, and inference.
- Trained generator and discriminator checkpoints included.
- Visual outputs included: training curves, real-vs-fake comparison, and generated face grids.
- Demonstrates core deep learning concepts like adversarial training, convolutional feature learning, and latent space sampling.

## Results Preview

### Generated Faces
![Generated Faces](generated_faces.png)

### Real vs Fake Comparison
![Real vs Fake](real_vs_fake.png)

### Training Loss Curves
![Training Loss](training_loss.png)

### Individual Face Samples
![Individual Faces](individual_faces.png)

## Tech Stack

- Python
- PyTorch, torchvision
- NumPy, Matplotlib, Pillow
- Jupyter Notebook
- KaggleHub (for CelebA download)

## Project Files

- `dcgan_fake_faces.ipynb` - Main notebook with full training + inference pipeline.
- `generator_celeba.pth` - Trained generator weights.
- `discriminator_celeba.pth` - Trained discriminator weights.
- `generated_faces.png` - Grid of generated fake faces.
- `real_vs_fake.png` - Real images compared against generated images.
- `training_loss.png` - Generator and discriminator loss over iterations.
- `individual_faces.png` - 4x4 generated sample panel.

## Model Setup

Core configuration used:

- `image_size = 64`
- `nz = 100` (latent vector)
- `ngf = 64`, `ndf = 64`
- `batch_size = 128`
- `num_epochs = 25`
- `lr = 0.0002`, `beta1 = 0.5`
- `manualSeed = 42`

Architecture follows the standard DCGAN design:

- Generator: transposed convolution blocks + batch norm + ReLU + final Tanh
- Discriminator: convolution blocks + batch norm + LeakyReLU + final Sigmoid

## Deep Learning and Neural Network Concepts Highlighted

- Generative modeling: learns the underlying face data distribution and synthesizes new samples.
- Adversarial learning: generator and discriminator compete in a minimax game to improve realism.
- Convolutional neural networks: both networks use deep convolutional blocks for hierarchical visual features.
- Transposed convolutions: generator upsamples low-dimensional latent vectors into full images.
- Batch normalization: stabilizes training and improves gradient flow in deep networks.
- Nonlinear activations: ReLU, LeakyReLU, Sigmoid, and Tanh improve expressiveness and output control.
- Latent space representation: random noise vectors map to meaningful visual variations in generated faces.
- Optimization dynamics: alternating Adam updates for generator and discriminator balance GAN training.
- Loss-based monitoring: BCE loss trends for both models help diagnose convergence and training stability.

## Quick Run

1. Install dependencies:

```bash
pip install torch torchvision matplotlib numpy Pillow kagglehub
```

2. Launch notebook:

```bash
jupyter notebook dcgan_fake_faces.ipynb
```

3. Run all cells in order.

## Dataset Note (Windows)

The notebook uses `os.symlink(...)` while preparing an `ImageFolder` directory. On Windows, symlink creation may require Administrator privileges or Developer Mode.

If symlink fails, switch to copy mode (`shutil.copy2`) in the dataset setup cell.

## Contributors

- Varun Kumar (2301730326)
- Ashish Dubey (2301730341)
- Bhaumik (2301730328)
- Satyam Jha (2301730306)
- Adil Khan (2301730323)

## Next Improvements

- Add FID / Inception Score evaluation
- Add epoch-wise checkpointing
- Add standalone `train.py` and `generate.py`
- Add TensorBoard logging

## License

Add a `LICENSE` file (MIT recommended) if publishing publicly.
