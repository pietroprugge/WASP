"""Generative Adversarial Network for synthetic exoplanet transit light curves."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch


class DreamGAN:
    """Generate synthetic transit light curves using a 1D GAN."""

    def __init__(self, config: dict):
        dream_cfg = config.get("dream", config)
        self.dream_cfg = dict(dream_cfg)

        self.csv_path = Path(dream_cfg.get("path", "data/tess_data.csv"))
        self.flux_scale = float(dream_cfg.get("flux_scale", 0.1))
        self.random_state = int(dream_cfg.get("random_state", 42))
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        if self.flux_scale <= 0:
            raise ValueError("flux_scale must be positive.")

        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

    def load_data(self):
        """Load and normalize planetary transit light curves."""

        df = pd.read_csv(self.csv_path)
        df.columns = df.columns.str.strip()

        flux_columns = [f"flux_{i:04d}" for i in range(1000)]

        # Select planetary transit candidates only.
        X = df.loc[df["label"] == 1, flux_columns].to_numpy(
            dtype=np.float32
        )

        n_original = len(X)

        # Exclude invalid curves without modifying the original CSV.
        valid = (
            np.isfinite(X).all(axis=1)
            & (X >= 0).all(axis=1)
            & (X <= 2).all(axis=1)
        )

        X = X[valid]

        # Normalize the baseline of each curve to unity.
        baseline = np.median(X, axis=1, keepdims=True)
        X = X / baseline

        # Scale around zero for a generator with tanh output.
        X = (X - 1.0) / self.flux_scale

        if np.max(np.abs(X)) > 1.0:
            raise ValueError(
                "Normalized flux exceeds [-1, 1]. "
                "Adjust flux_scale in the YAML configuration."
            )

        # Conv1d expects (batch, channels, sequence_length).
        X = X[:, np.newaxis, :]

        print(f"Original planetary curves: {n_original}")
        print(f"Valid training curves: {len(X)}")
        print(f"Excluded curves: {n_original - len(X)}")
        print(f"Training tensor shape: {X.shape}")

        return torch.from_numpy(X)

    def reconstruct_flux(self, generated):
        """Convert generated values back to normalized physical flux."""
        return 1.0 + self.flux_scale * generated


    def train_model(
        self,
        epochs=50,
        batch_size=32,
        latent_dim=100,
        learning_rate=0.0002,
        max_batches=None,
    ):
        """Train Generator and Discriminator adversarially."""

        from torch.utils.data import DataLoader, TensorDataset

        if epochs < 1 or batch_size < 1 or latent_dim < 1:
            raise ValueError("epochs, batch_size and latent_dim must be positive.")

        # Load real planetary transit light curves.
        real_curves = self.load_data()

        loader = DataLoader(
            TensorDataset(real_curves),
            batch_size=batch_size,
            shuffle=True,
        )

        # Initialize the two neural networks.
        self.generator = Generator(latent_dim).to(self.device)
        self.discriminator = Discriminator().to(self.device)

        criterion = nn.BCELoss()

        optimizer_G = torch.optim.Adam(
            self.generator.parameters(),
            lr=learning_rate,
            betas=(0.5, 0.999),
        )

        optimizer_D = torch.optim.Adam(
            self.discriminator.parameters(),
            lr=learning_rate,
            betas=(0.5, 0.999),
        )

        history = {"g_loss": [], "d_loss": []}

        print(f"Training on: {self.device}")

        for epoch in range(epochs):

            self.generator.train()
            self.discriminator.train()

            epoch_g_losses = []
            epoch_d_losses = []

            for step, (real,) in enumerate(loader, start=1):

                if max_batches is not None and step > max_batches:
                    break

                real = real.to(self.device)
                current_batch_size = real.size(0)

                # ====================================
                # 1. TRAIN DISCRIMINATOR
                # ====================================

                optimizer_D.zero_grad()

                # Real curves should be classified as real.
                real_predictions = self.discriminator(real)

                loss_real = criterion(
                    real_predictions,
                    torch.ones_like(real_predictions),
                )

                # Generate synthetic curves from random noise.
                noise = torch.randn(
                    current_batch_size,
                    latent_dim,
                    device=self.device,
                )

                fake = self.generator(noise)

                # Detach prevents updating G during D training.
                fake_predictions = self.discriminator(fake.detach())

                loss_fake = criterion(
                    fake_predictions,
                    torch.zeros_like(fake_predictions),
                )

                loss_D = loss_real + loss_fake
                loss_D.backward()
                optimizer_D.step()

                # ====================================
                # 2. TRAIN GENERATOR
                # ====================================

                # Freeze D parameters, but keep gradients
                # flowing through D to the Generator.
                for parameter in self.discriminator.parameters():
                    parameter.requires_grad_(False)

                optimizer_G.zero_grad()

                predictions = self.discriminator(fake)

                # G wants generated curves classified as real.
                loss_G = criterion(
                    predictions,
                    torch.ones_like(predictions),
                )

                loss_G.backward()
                optimizer_G.step()

                for parameter in self.discriminator.parameters():
                    parameter.requires_grad_(True)

                epoch_d_losses.append(loss_D.item())
                epoch_g_losses.append(loss_G.item())

            if not epoch_g_losses:
                raise RuntimeError("No training batches were processed.")

            avg_g = float(np.mean(epoch_g_losses))
            avg_d = float(np.mean(epoch_d_losses))

            history["g_loss"].append(avg_g)
            history["d_loss"].append(avg_d)

            print(
                f"Epoch [{epoch + 1}/{epochs}] "
                f"D_loss: {avg_d:.4f} "
                f"G_loss: {avg_g:.4f}"
            )

        return history


    def save_results(self, history, output_dir, n_curves=4):
        """Save trained networks, synthetic light curves and figures."""

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        if not hasattr(self, "generator"):
            raise RuntimeError("Train the GAN before saving results.")

        if n_curves < 1:
            raise ValueError("n_curves must be positive.")

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save trained network weights.
        torch.save(
            self.generator.state_dict(),
            output_dir / "generator.pt"
        )
        torch.save(
            self.discriminator.state_dict(),
            output_dir / "discriminator.pt"
        )

        # Generate new light curves.
        self.generator.eval()

        with torch.no_grad():
            noise = torch.randn(
                n_curves,
                self.generator.latent_dim,
                device=self.device,
            )
            synthetic = self.generator(noise)

        synthetic = synthetic.cpu().numpy()[:, 0, :]
        synthetic_flux = self.reconstruct_flux(synthetic)

        np.savez_compressed(
            output_dir / "generated_curves.npz",
            flux=synthetic_flux,
        )

        # Plot synthetic and real light curves.
        real = self.load_data()[:n_curves].numpy()[:, 0, :]
        real_flux = self.reconstruct_flux(real)

        fig, axes = plt.subplots(
            n_curves, 1,
            figsize=(11, 2.5 * n_curves),
            squeeze=False,
        )

        for i in range(n_curves):
            ax = axes[i, 0]
            ax.plot(
                real_flux[i],
                label="Real TESS curve",
                alpha=0.8,
            )
            ax.plot(
                synthetic_flux[i],
                label="GAN-generated curve",
                alpha=0.8,
            )
            ax.set_ylabel("Normalized flux")
            ax.set_xlabel("Sample index")
            ax.legend()

        fig.tight_layout()
        fig.savefig(
            output_dir / "real_vs_generated.png",
            dpi=150,
        )
        plt.close(fig)

        # Save training history.
        np.savez_compressed(
            output_dir / "training_history.npz",
            g_loss=history["g_loss"],
            d_loss=history["d_loss"],
        )

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(history["g_loss"], label="Generator")
        ax.plot(history["d_loss"], label="Discriminator")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Binary cross-entropy loss")
        ax.legend()
        fig.tight_layout()
        fig.savefig(
            output_dir / "training_losses.png",
            dpi=150,
        )
        plt.close(fig)

        print(f"GAN results saved to: {output_dir}")



    def run(self):
        """Run GAN training and save its results using YAML settings."""

        cfg = self.dream_cfg

        epochs = int(cfg.get("epochs", 50))
        batch_size = int(cfg.get("batch_size", 16))
        latent_dim = int(cfg.get("latent_dim", 100))
        learning_rate = float(cfg.get("learning_rate", 0.0002))
        n_curves = int(cfg.get("n_curves", 4))

        max_batches = cfg.get("max_batches")
        if max_batches is not None:
            max_batches = int(max_batches)

        output_dir = cfg.get(
            "output_dir",
            "assignment2/GAN_outputs/final"
        )

        print("\n=== DANEEL: DREAM GAN ===")
        print(f"Dataset: {self.csv_path}")
        print(f"Epochs: {epochs}")
        print(f"Batch size: {batch_size}")
        print(f"Device: {self.device}")

        history = self.train_model(
            epochs=epochs,
            batch_size=batch_size,
            latent_dim=latent_dim,
            learning_rate=learning_rate,
            max_batches=max_batches,
        )

        self.save_results(
            history=history,
            output_dir=output_dir,
            n_curves=n_curves,
        )

        print("GAN execution completed.")

# ============================================================
# GENERATOR
# Adapted from the PyTorch DCGAN in the theoretical lecture.
# ============================================================

import torch.nn as nn


class Generator(nn.Module):
    """Generate synthetic 1D light curves from random noise."""

    def __init__(self, latent_dim=100):
        super().__init__()

        self.latent_dim = latent_dim

        self.network = nn.Sequential(
            # Random vector -> 64 feature maps of length 125
            nn.Linear(latent_dim, 64 * 125),
            nn.Unflatten(1, (64, 125)),

            # 125 -> 250 samples
            nn.ConvTranspose1d(
                64, 64, kernel_size=4, stride=2, padding=1,
                bias=False
            ),
            nn.BatchNorm1d(64),
            nn.ReLU(True),

            # 250 -> 500 samples
            nn.ConvTranspose1d(
                64, 32, kernel_size=4, stride=2, padding=1,
                bias=False
            ),
            nn.BatchNorm1d(32),
            nn.ReLU(True),

            # 500 -> 1000 samples
            nn.ConvTranspose1d(
                32, 1, kernel_size=4, stride=2, padding=1,
                bias=False
            ),
            nn.Tanh()
        )

    def forward(self, z):
        return self.network(z)


# ============================================================
# DISCRIMINATOR
# 1D adaptation of the DCGAN discriminator.
# ============================================================

class Discriminator(nn.Module):
    """Distinguish real transit light curves from generated ones."""

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            # Input: (batch, 1, 1000)

            # 1000 -> 500 samples
            nn.Conv1d(
                1, 16, kernel_size=4, stride=2, padding=1
            ),
            nn.LeakyReLU(0.2, inplace=True),

            # 500 -> 250 samples
            nn.Conv1d(
                16, 32, kernel_size=4, stride=2, padding=1,
                bias=False
            ),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(0.2, inplace=True),

            # 250 -> 125 samples
            nn.Conv1d(
                32, 64, kernel_size=4, stride=2, padding=1,
                bias=False
            ),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.2, inplace=True),

            # Classification: real or fake
            nn.Flatten(),
            nn.Linear(64 * 125, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.network(x)
