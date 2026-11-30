"""Generative Adversarial Network for synthetic exoplanet transit light curves."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch


class DreamGAN:
    """Generate synthetic transit light curves using a 2D GAN."""

    def __init__(self, config: dict): #consturctor of the class, it takes a configuration dictionary as input
        # Accept either the complete YAML mapping (with a "dream" section) or that section directly, matching other daneel model classes.
        dream_cfg = config.get("dream", config)
        self.dream_cfg = dict(dream_cfg)

        # Missing YAML keys use these defaults; relative paths are resolved
        # against the directory from which the command is launched.
        self.csv_path = Path(dream_cfg.get("path", "data/tess_data.csv"))
        self.flux_scale = float(dream_cfg.get("flux_scale", 0.1))
        self.random_state = int(dream_cfg.get("random_state", 42))
        self.latent_prior = str(dream_cfg.get("latent_prior", "normal")).lower()

        if self.latent_prior not in {"normal", "uniform"}:
            raise ValueError("latent_prior must be either 'normal' or 'uniform'.")
        # Fall back to CPU when a usable CUDA device is unavailable.
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        if self.flux_scale <= 0:
            raise ValueError("flux_scale must be positive.")

        # Seed the random draws used for latent noise and data shuffling.
        # This improves repeatability but does not enforce fully deterministic CUDA operations.
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)
    
    def sample_latent(self, batch_size, latent_dim):
    
        if self.latent_prior == "normal":
            return torch.randn(batch_size, latent_dim, device=self.device)

        #limit = np.sqrt(3.0)
        return ( 2.0 * torch.rand(batch_size, latent_dim, device=self.device) - 1.0) #* limit







     
    def train_model_2d(
        self,
        epochs=50,
        batch_size=16,
        latent_dim=100,
        learning_rate=0.0002,
        max_batches=None,
        ):

        from torch.utils.data import DataLoader, TensorDataset

        if epochs < 1 or batch_size < 1 or latent_dim < 1:
            raise ValueError(
                "epochs, batch_size and latent_dim must be positive."
            )

        # Load the preprocessed 44x44 representations.
        real_images = self.load_data_2d()

        loader = DataLoader(
            TensorDataset(real_images),
            batch_size=batch_size,
            shuffle=True,
        )

        # Keep the 2D networks separate from the original 1D networks.
        self.generator_2d = Generator2D(latent_dim).to(self.device)
        self.discriminator_2d = Discriminator2D().to(self.device)

        criterion = nn.BCELoss()

        # Use the same optimizer settings as in the 1D experiment.
        optimizer_G = torch.optim.Adam(
            self.generator_2d.parameters(),
            lr=learning_rate,
            betas=(0.5, 0.999),
        )

        optimizer_D = torch.optim.Adam(
            self.discriminator_2d.parameters(),
            lr=learning_rate,
            betas=(0.5, 0.999),
        )

        history = {"g_loss": [], "d_loss": []}

        print(f"Training 2D GAN on: {self.device}")

        for epoch in range(epochs):

            self.generator_2d.train()
            self.discriminator_2d.train()

            epoch_g_losses = []
            epoch_d_losses = []

            for step, (real,) in enumerate(loader, start=1):

                if max_batches is not None and step > max_batches:
                    break

                real = real.to(self.device)
                current_batch_size = real.size(0)

                # ====================================
                # 1. TRAIN DISCRIMINATOR 2D
                # ====================================

                optimizer_D.zero_grad()

                # Real 44x44 representations have target label 1.
                real_predictions = self.discriminator_2d(real)

                loss_real = criterion(
                    real_predictions,
                    torch.ones_like(real_predictions),
                )
  
                noise = self.sample_latent(current_batch_size, latent_dim)

                # Generate synthetic 44x44 representations.
                fake = self.generator_2d(noise)

                # Detach to avoid propagating D's loss into G.
                fake_predictions = self.discriminator_2d(fake.detach())

                loss_fake = criterion(
                    fake_predictions,
                    torch.zeros_like(fake_predictions),
                )

                loss_D = loss_real + loss_fake

                loss_D.backward()
                optimizer_D.step()

                # ====================================
                # 2. TRAIN GENERATOR 2D
                # ====================================

                # Freeze D's weights while allowing gradients
                # to propagate through D towards G.
                for parameter in self.discriminator_2d.parameters():
                    parameter.requires_grad_(False)

                optimizer_G.zero_grad()

                # Reuse the generated images without detach().
                predictions = self.discriminator_2d(fake)

                loss_G = criterion(
                    predictions,
                    torch.ones_like(predictions),
                )

                loss_G.backward()
                optimizer_G.step()

                # Enable D gradients again for the next batch.
                for parameter in self.discriminator_2d.parameters():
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
                f"2D Epoch [{epoch + 1}/{epochs}] "
                f"D_loss: {avg_d:.4f} "
                f"G_loss: {avg_g:.4f}"
            )

        return history






    
 

    def save_results_2d(self, history, output_dir, n_curves=8):

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        if not hasattr(self, "generator_2d"):
            raise RuntimeError("Train the 2D GAN before saving results.")

        if n_curves < 1:
            raise ValueError("n_curves must be positive.")

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # ============================================================
        # 1. SAVE TRAINED MODELS
        # ============================================================
        torch.save(
            self.generator_2d.state_dict(),
            output_dir / "generator_2d.pt",
        )
        torch.save(
            self.discriminator_2d.state_dict(),
            output_dir / "discriminator_2d.pt",
        )

        # ============================================================
        # 2. GENERATE SYNTHETIC CURVES
        # ============================================================
        self.generator_2d.eval()

        with torch.no_grad():
            noise = self.sample_latent(n_curves, self.generator_2d.latent_dim)
            synthetic_images = self.generator_2d(noise)

        synthetic_flux = self.reconstruct_generated_flux(synthetic_images)

        np.savez_compressed(
            output_dir / "generated_curves_2d.npz",
            flux=synthetic_flux,
            images=synthetic_images.detach().cpu().numpy(),
        )

        # ============================================================
        # 3. LOAD REAL CURVES FOR COMPARISON
        # ============================================================
        real_images = self.load_data_2d()[:n_curves]
        real_flux = self.reconstruct_generated_flux(real_images)

        # ============================================================
        # 4. PLOT REAL VS GENERATED CURVES
        # ============================================================
        fig, axes = plt.subplots(
            n_curves, 1,
            figsize=(11, 2.5 * n_curves),
            squeeze=False,
        )

        for i in range(n_curves):
            ax = axes[i, 0]

            ax.plot(
                real_flux[i],
                linewidth=1.2,
                alpha=0.85,
                label="Real TESS curve",
            )
            ax.plot(
                synthetic_flux[i],
                linewidth=1.2,
                alpha=0.85,
                label="2D GAN-generated curve",
            )

            ax.set_ylabel("Normalized flux")
            ax.set_xlabel("Sample index")
            ax.grid(alpha=0.25)
            ax.legend(loc="best")

        fig.suptitle("2D GAN — Real vs generated light curves", fontsize=14)
        fig.tight_layout(rect=[0, 0, 1, 0.98])
        fig.savefig(
            output_dir / "real_vs_generated_2d.png",
            dpi=150,
        )
        plt.close(fig)

        # ============================================================
        # 5. SAVE TRAINING HISTORY
        # ============================================================
        np.savez_compressed(
            output_dir / "training_history_2d.npz",
            g_loss=history["g_loss"],
            d_loss=history["d_loss"],
        )

        # ============================================================
        # 6. PLOT SMOOTHED TRAINING LOSSES
        # ============================================================
        g_loss = np.asarray(history["g_loss"], dtype=float)
        d_loss = np.asarray(history["d_loss"], dtype=float)
        epochs = np.arange(1, len(g_loss) + 1)

        window = 100
        if len(g_loss) < window:
            window = max(5, len(g_loss) // 5)

        def moving_average(values, window):
            return np.convolve(
                values,
                np.ones(window) / window,
                mode="valid",
            )

        g_smooth = moving_average(g_loss, window)
        d_smooth = moving_average(d_loss, window)
        smooth_epochs = epochs[window - 1:]

        fig, ax = plt.subplots(figsize=(9, 5))

        ax.plot(
            smooth_epochs,
            g_smooth,
            linewidth=2.4,
            label="Generator",
        )
        ax.plot(
            smooth_epochs,
            d_smooth,
            linewidth=2.4,
            label="Discriminator",
        )

        ax.set_xscale("log")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Binary cross-entropy loss")
        ax.set_title("2D GAN — Smoothed training losses")
        ax.grid(alpha=0.3)
        ax.legend(loc="best")

        fig.tight_layout()
        fig.savefig(
            output_dir / "training_losses_2d.png",
            dpi=150,
        )
        plt.close(fig)

        print(f"2D GAN results saved to: {output_dir}")



    def run(self):
        
        cfg = self.dream_cfg

        model = str(cfg.get("model", "2d")).lower()

        if model != "2d":
            raise ValueError(
                "Only the 2D GAN is supported. Set dream.model to '2d'."
            )

        epochs = int(cfg.get("epochs", 50))
        batch_size = int(cfg.get("batch_size", 32))
        latent_dim = int(cfg.get("latent_dim", 100))
        learning_rate = float(cfg.get("learning_rate", 0.0002))
        n_curves = int(cfg.get("n_curves", 8))

        max_batches = cfg.get("max_batches")

        if max_batches is not None:
            max_batches = int(max_batches)

        output_dir = cfg.get(
            "output_dir",
            "assignment2/GAN_outputs/2d",
        )

        print("\n=== DANEEL: 2D GAN ===")
        print(f"Dataset: {self.csv_path}")
        print(f"Epochs: {epochs}")
        print(f"Batch size: {batch_size}")
        print(f"Latent dimension: {latent_dim}")
        print(f"Learning rate: {learning_rate}")
        print(f"Device: {self.device}")
        print(f"Latent prior: {self.latent_prior}")

        history = self.train_model_2d(
            epochs=epochs,
            batch_size=batch_size,
            latent_dim=latent_dim,
            learning_rate=learning_rate,
            max_batches=max_batches,
        )

        self.save_results_2d(
            history=history,
            output_dir=output_dir,
            n_curves=n_curves,
        )

        print("2D GAN execution completed.")

    def load_data_2d(self):
    
        df = pd.read_csv(self.csv_path)
        df.columns = df.columns.str.strip()

        flux_columns = [f"flux_{i:04d}" for i in range(1000)]
        error_columns = [f"flux_err_{i:04d}" for i in range(1000)]

    # Keep only planetary candidates
        flux = df.loc[df["label"] == 1, flux_columns].to_numpy(dtype=np.float32)
        err = df.loc[df["label"] == 1, error_columns].to_numpy(dtype=np.float32)

        n_original = len(flux)

    # Keep only curves with finite values; for fluxes we also reject the
    # clearly anomalous curve with values outside [0, 2].
        valid = (
        np.isfinite(flux).all(axis=1)
        & np.isfinite(err).all(axis=1)
        & (flux >= 0).all(axis=1)
        & (flux <= 2).all(axis=1)
        & (err >= 0).all(axis=1)
        )

        flux = flux[valid]
        err = err[valid]

    # ---------------------------
    # 1) Normalize flux block
    # ---------------------------
        baseline = np.median(flux, axis=1, keepdims=True)
        flux = flux / baseline
        flux = (flux - 1.0) / self.flux_scale

        if np.max(np.abs(flux)) > 1.0:
            raise ValueError(
            "Scaled flux exceeds [-1, 1]. Adjust flux_scale."
        )

    
    # ---------------------------
    # 2) Normalize uncertainty block
    # ---------------------------
        self.err_min = float(err.min())
        self.err_max = float(err.max())

        if self.err_max <= self.err_min:
            raise ValueError("Invalid uncertainty range.")

        err = 2.0 * (err - self.err_min) / (self.err_max - self.err_min) - 1.0

    # ---------------------------
    # 3) Build 2000-vector
    # ---------------------------
        combined = np.concatenate([flux, err], axis=1)

    # Truncate 2000 -> 1936
        combined = combined[:, :1936]

    # Reshape to 44 x 44
        combined = combined.reshape(-1, 1, 44, 44)

        print(f"Original planetary curves: {n_original}")
        print(f"Valid curves: {len(combined)}")
        print(f"Excluded curves: {n_original - len(combined)}")
        print(f"2D GAN tensor shape: {combined.shape}")

        return torch.from_numpy(combined)
    
    def reconstruct_generated_flux(self, generated_tensor):

        generated = generated_tensor.detach().cpu().numpy()

    # (batch, 1, 44, 44) -> (batch, 1936)
        flat = generated.reshape(generated.shape[0], -1)

    # First 1000 entries are flux, remaining 936 are truncated uncertainties
        flux_scaled = flat[:, :1000]

    # Inverse scaling of the flux block
        flux_reconstructed = flux_scaled * self.flux_scale + 1.0

        return flux_reconstructed

# ============================================================
# GENERATOR
# ============================================================
    
import torch.nn as nn




class Generator2D(nn.Module):
    """Generate 44x44 synthetic light-curve representations."""

    def __init__(self, latent_dim=100):
        super().__init__()

        self.latent_dim = latent_dim

        self.network = nn.Sequential(

            # Transform a random vector into 64 feature maps of size 11x11.
            nn.Linear(latent_dim, 64 * 11 * 11),
            nn.Unflatten(1, (64, 11, 11)),

            # Upsampling: 11x11 -> 22x22.
            nn.ConvTranspose2d(
                64, 32,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(32),
            nn.ReLU(True),

            # Upsampling: 22x22 -> 44x44.
            nn.ConvTranspose2d(
                32, 1,
                kernel_size=4,
                stride=2,
                padding=1
            ),

            # Match the [-1, 1] range of the preprocessed data.
            nn.Tanh()
        )

    def forward(self, z):
        return self.network(z)
# ============================================================
# DISCRIMINATOR
# ============================================================



class Discriminator2D(nn.Module):
    """Classify real and generated 44x44 representations."""

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(

            # Input: (batch, 1, 44, 44).

            # Downsampling: 44x44 -> 22x22.
            nn.Conv2d(
                1, 32,
                kernel_size=4,
                stride=2,
                padding=1
            ),
            nn.LeakyReLU(0.2, inplace=True),

            # Downsampling: 22x22 -> 11x11.
            nn.Conv2d(
                32, 64,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),

            # Convert 64 feature maps of size 11x11 into one score.
            nn.Flatten(),
            nn.Linear(64 * 11 * 11, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.network(x)



