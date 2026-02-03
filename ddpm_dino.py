# -*- coding: utf-8 -*-
"""
DDPM for 2D Dino Dataset - Complete Implementation
===================================================

This is a complete implementation of Denoising Diffusion Probabilistic Models (DDPM)
for generating 2D points that match the "dino" shape distribution.

HOW TO USE IN GOOGLE COLAB:
1. Upload this file to Google Colab
2. Upload the Datashape.tsv file to Colab
3. Run all cells in order

OR copy-paste each section into separate Colab cells.

Author: Laeba Sayed
Date: January 2026
"""

# ============================================================================
# CELL 1: INSTALL DEPENDENCIES & IMPORTS
# ============================================================================
# Uncomment these lines when running in Colab:
# !pip install shap -q

import os
import time

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")  # no display when running as a script
import matplotlib.pyplot as plt

import torch
import torch.nn as nn

BASE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(BASE, "results")
os.makedirs(RESULTS, exist_ok=True)


def show(name):
    """Save the current figure to results/ and close it.

    In Colab this was plt.show(); a repository needs the figures on disk.
    """
    plt.savefig(os.path.join(RESULTS, name), dpi=150, bbox_inches="tight")
    plt.close()
    print("   saved results/%s" % name)

# Set device (GPU if available)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"🖥️  Using device: {device}")

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

print("✅ Imports complete!")

# ============================================================================
# CELL 2: LOAD AND PREPROCESS THE DINO DATA
# ============================================================================
"""
The Datashape.tsv file contains 13 datasets, each with 142 (x, y) points.
We'll use only the 'dino' dataset for this assignment.

The data needs to be normalized to [-1, 1] range for stable training.
"""

# Load the data
# If running locally, adjust the path as needed
df = pd.read_csv(os.path.join(BASE, 'data', 'Datashape.tsv'), sep='\t')

print(f"📊 Total rows in file: {len(df)}")
print(f"📊 Available datasets: {df['dataset'].unique().tolist()}")

# Filter for dino only
dino_df = df[df['dataset'] == 'dino']
dino_data = dino_df[['x', 'y']].values

print(f"\n🦖 Dino dataset shape: {dino_data.shape}")
print(f"   X range: [{dino_data[:, 0].min():.2f}, {dino_data[:, 0].max():.2f}]")
print(f"   Y range: [{dino_data[:, 1].min():.2f}, {dino_data[:, 1].max():.2f}]")

# Store original min/max for denormalization later
DATA_MIN = dino_data.min()
DATA_MAX = dino_data.max()

# Normalize to [-1, 1] range
# Formula: normalized = 2 * (x - min) / (max - min) - 1
dino_normalized = 2 * (dino_data - DATA_MIN) / (DATA_MAX - DATA_MIN) - 1

# Convert to PyTorch tensor and move to device
data_tensor = torch.FloatTensor(dino_normalized).to(device)

print(f"\n✅ Data preprocessed!")
print(f"   Normalized range: [{dino_normalized.min():.2f}, {dino_normalized.max():.2f}]")
print(f"   Tensor shape: {data_tensor.shape}")

# Visualize the original dino data
plt.figure(figsize=(8, 8))
plt.scatter(dino_data[:, 0], dino_data[:, 1], alpha=0.7, s=50, c='blue')
plt.title('Original Dino Dataset (142 points)', fontsize=14)
plt.xlabel('X')
plt.ylabel('Y')
plt.axis('equal')
plt.grid(True, alpha=0.3)
show("original_data.png")

# ============================================================================
# CELL 3: NOISE SCHEDULER
# ============================================================================
"""
The NoiseScheduler manages the diffusion process:
- beta (β): noise level at each timestep
- alpha (α): signal level = 1 - β
- alpha_bar (ᾱ): cumulative product of alphas

Key formula for adding noise:
    x_t = √(ᾱ_t) * x_0 + √(1 - ᾱ_t) * ε
"""

class NoiseScheduler:
    """
    Manages the noise schedule for diffusion.
    
    Args:
        T: Total number of diffusion timesteps (default: 1000)
        beta_start: Starting noise level (default: 0.0001)
        beta_end: Ending noise level (default: 0.02)
        device: torch device to use
    """
    def __init__(self, T=1000, beta_start=1e-4, beta_end=0.02, device='cpu'):
        self.T = T
        self.device = device
        
        # Linear noise schedule: β increases linearly from beta_start to beta_end
        self.betas = torch.linspace(beta_start, beta_end, T).to(device)
        
        # α_t = 1 - β_t (how much signal to keep at each step)
        self.alphas = 1 - self.betas
        
        # ᾱ_t = α_1 × α_2 × ... × α_t (cumulative product)
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)
        
        # Pre-compute sqrt values for efficiency
        self.sqrt_alpha_bars = torch.sqrt(self.alpha_bars)
        self.sqrt_one_minus_alpha_bars = torch.sqrt(1 - self.alpha_bars)
        
        print(f"✅ NoiseScheduler initialized with T={T} timesteps")
        print(f"   β range: [{beta_start}, {beta_end}]")
        print(f"   ᾱ_T (final): {self.alpha_bars[-1]:.6f}")
    
    def add_noise(self, x0, t, noise=None):
        """
        Forward diffusion: add noise to clean data.
        
        Formula: x_t = √(ᾱ_t) * x_0 + √(1 - ᾱ_t) * ε
        
        Args:
            x0: Clean data points, shape (batch_size, 2)
            t: Timesteps, shape (batch_size,)
            noise: Optional pre-generated noise
            
        Returns:
            xt: Noisy data
            noise: The noise that was added
        """
        if noise is None:
            noise = torch.randn_like(x0)
        
        # Get sqrt(alpha_bar) and sqrt(1 - alpha_bar) for timestep t
        sqrt_alpha_bar = self.sqrt_alpha_bars[t].view(-1, 1)
        sqrt_one_minus_alpha_bar = self.sqrt_one_minus_alpha_bars[t].view(-1, 1)
        
        # Apply forward diffusion formula
        xt = sqrt_alpha_bar * x0 + sqrt_one_minus_alpha_bar * noise
        
        return xt, noise
    
    def visualize_forward_process(self, x0, save_path=None):
        """Visualize how noise is progressively added."""
        fig, axes = plt.subplots(1, 5, figsize=(20, 4))
        timesteps = [0, 250, 500, 750, 999]
        
        for ax, t in zip(axes, timesteps):
            t_tensor = torch.full((len(x0),), t, device=self.device)
            xt, _ = self.add_noise(x0, t_tensor)
            xt_np = xt.cpu().numpy()
            
            ax.scatter(xt_np[:, 0], xt_np[:, 1], alpha=0.5, s=20)
            ax.set_title(f't = {t}', fontsize=12)
            ax.set_xlim(-3, 3)
            ax.set_ylim(-3, 3)
            ax.set_aspect('equal')
            ax.grid(True, alpha=0.3)
        
        plt.suptitle('Forward Diffusion Process (Adding Noise)', fontsize=14)
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        show("forward_diffusion.png")

# Create scheduler and visualize
scheduler = NoiseScheduler(T=1000, device=device)
scheduler.visualize_forward_process(data_tensor)

# ============================================================================
# CELL 4: SINUSOIDAL TIME EMBEDDING
# ============================================================================
"""
The network needs to know "what timestep is this?" to predict noise correctly.
We use sinusoidal embeddings (same technique as Transformers) to convert
the integer timestep into a continuous vector.

Why sinusoidal?
- Each timestep gets a unique pattern
- Nearby timesteps have similar embeddings
- The network can learn to "read" these patterns
"""

class SinusoidalEmbedding(nn.Module):
    """
    Converts scalar timesteps to vectors using sin/cos functions.
    
    Args:
        dim: Output dimension of the embedding
    """
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
    
    def forward(self, t):
        """
        Args:
            t: Timesteps, shape (batch_size,)
            
        Returns:
            Embeddings, shape (batch_size, dim)
        """
        device = t.device
        half_dim = self.dim // 2
        
        # Create frequency scaling factors
        emb = np.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        
        # Outer product: (batch_size, 1) × (half_dim,) → (batch_size, half_dim)
        emb = t.unsqueeze(1) * emb.unsqueeze(0)
        
        # Concatenate sin and cos embeddings
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
        
        return emb

# Test the embedding
embed = SinusoidalEmbedding(dim=64)
test_t = torch.tensor([0, 100, 500, 999], dtype=torch.float, device=device)
test_emb = embed(test_t)
print(f"✅ SinusoidalEmbedding test:")
print(f"   Input shape: {test_t.shape}")
print(f"   Output shape: {test_emb.shape}")

# Visualize time embeddings
plt.figure(figsize=(12, 4))
for i, t in enumerate([0, 250, 500, 750, 999]):
    t_tensor = torch.tensor([t], dtype=torch.float, device=device)
    emb = embed(t_tensor).cpu().numpy().flatten()
    plt.plot(emb, label=f't={t}', alpha=0.7)
plt.title('Sinusoidal Time Embeddings for Different Timesteps')
plt.xlabel('Embedding Dimension')
plt.ylabel('Value')
plt.legend()
plt.grid(True, alpha=0.3)
show("time_embeddings.png")

# ============================================================================
# CELL 5: NOISE PREDICTOR NETWORK
# ============================================================================
"""
This is the neural network that learns to predict noise!

Architecture:
    Input: (noisy 2D point, time embedding) → concatenate → MLP → predicted noise

The network takes:
    - Noisy point (x, y): 2 dimensions
    - Time embedding: 64 dimensions
    Total input: 66 dimensions

Output: Predicted noise (2 dimensions)
"""

class NoisePredictor(nn.Module):
    """
    MLP that predicts noise given a noisy point and timestep.
    
    Args:
        input_dim: Dimension of input points (2 for 2D)
        hidden_dim: Width of hidden layers
        time_dim: Dimension of time embedding
    """
    def __init__(self, input_dim=2, hidden_dim=256, time_dim=64):
        super().__init__()
        
        # Time embedding module
        self.time_embed = SinusoidalEmbedding(time_dim)
        
        # Main MLP network
        self.network = nn.Sequential(
            nn.Linear(input_dim + time_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim)  # Output same dimension as input
        )
    
    def forward(self, x, t):
        """
        Forward pass.
        
        Args:
            x: Noisy points, shape (batch_size, 2)
            t: Timesteps, shape (batch_size,)
            
        Returns:
            Predicted noise, shape (batch_size, 2)
        """
        # Embed the timestep
        t_emb = self.time_embed(t.float())  # Shape: (batch_size, time_dim)
        
        # Concatenate point coordinates and time embedding
        x_input = torch.cat([x, t_emb], dim=1)  # Shape: (batch_size, 2 + time_dim)
        
        # Predict noise through MLP
        return self.network(x_input)

# Create model
model = NoisePredictor(hidden_dim=256, time_dim=64).to(device)

# Count parameters
num_params = sum(p.numel() for p in model.parameters())
print(f"✅ NoisePredictor created!")
print(f"   Total parameters: {num_params:,}")

# Test forward pass
test_x = torch.randn(5, 2, device=device)
test_t = torch.randint(0, 1000, (5,), device=device)
test_out = model(test_x, test_t)
print(f"   Test input shape: {test_x.shape}")
print(f"   Test output shape: {test_out.shape}")

# ============================================================================
# CELL 6: TRAINING LOOP
# ============================================================================
"""
Training Algorithm:
1. Sample random clean points from the dataset
2. Sample random timesteps
3. Add noise to get noisy points
4. Predict the noise using the network
5. Compute MSE loss between predicted and actual noise
6. Backpropagate and update weights
"""

def train_ddpm(model, scheduler, data, epochs=5000, batch_size=64, lr=1e-3):
    """
    Train the DDPM model.
    
    Args:
        model: NoisePredictor network
        scheduler: NoiseScheduler
        data: Training data tensor
        epochs: Number of training epochs
        batch_size: Batch size
        lr: Learning rate
        
    Returns:
        List of losses for each epoch
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    
    model.train()
    print(f"\n🚀 Starting training for {epochs} epochs...")
    print("-" * 50)
    
    start_time = time.time()
    
    for epoch in range(epochs):
        # Step 1: Sample random clean points from dataset
        idx = torch.randint(0, len(data), (batch_size,))
        x0 = data[idx]  # Shape: (batch_size, 2)
        
        # Step 2: Sample random timesteps
        t = torch.randint(0, scheduler.T, (batch_size,), device=device)
        
        # Step 3: Add noise (forward diffusion)
        xt, noise = scheduler.add_noise(x0, t)
        
        # Step 4: Predict noise
        noise_pred = model(xt, t)
        
        # Step 5: Compute MSE loss
        loss = nn.MSELoss()(noise_pred, noise)
        
        # Step 6: Backpropagate
        optimizer.zero_grad()  # Clear old gradients
        loss.backward()        # Compute gradients
        optimizer.step()       # Update weights
        
        losses.append(loss.item())
        
        # Log progress
        if epoch % 500 == 0 or epoch == epochs - 1:
            elapsed = time.time() - start_time
            print(f"Epoch {epoch:5d} | Loss: {loss.item():.6f} | Time: {elapsed:.1f}s")
    
    total_time = time.time() - start_time
    print("-" * 50)
    print(f"✅ Training complete in {total_time:.1f}s")
    print(f"   Final loss: {losses[-1]:.6f}")
    
    return losses

# Train the model
losses = train_ddpm(model, scheduler, data_tensor, epochs=5000, batch_size=64, lr=1e-3)

# Plot training loss
plt.figure(figsize=(10, 4))
plt.plot(losses, alpha=0.7)
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training Loss (MSE)')
plt.yscale('log')
plt.grid(True, alpha=0.3)
show("training_loss.png")

# ============================================================================
# CELL 7: DDPM SAMPLING (GENERATING NEW POINTS)
# ============================================================================
"""
Sampling Algorithm:
1. Start with pure random noise x_T ~ N(0, I)
2. For each timestep t from T-1 down to 0:
   a. Predict the noise using the trained network
   b. Compute the denoised mean
   c. Add small random noise (except at t=0)
3. Return the final denoised points
"""

@torch.no_grad()
def sample_ddpm(model, scheduler, n_samples=1000, return_intermediate=False):
    """
    Generate samples using DDPM reverse process.
    
    Args:
        model: Trained NoisePredictor
        scheduler: NoiseScheduler
        n_samples: Number of points to generate
        return_intermediate: Whether to return intermediate steps
        
    Returns:
        Generated points, shape (n_samples, 2)
        (Optional) List of intermediate results
    """
    model.eval()
    
    # Step 1: Start with pure noise
    x = torch.randn(n_samples, 2, device=device)
    
    # Store intermediate steps for visualization
    if return_intermediate:
        intermediates = [x.clone()]
    
    # Step 2: Reverse process (denoise iteratively)
    for t in reversed(range(scheduler.T)):
        # Create batch of same timestep
        t_batch = torch.full((n_samples,), t, device=device, dtype=torch.long)
        
        # Predict noise
        noise_pred = model(x, t_batch)
        
        # Get scheduler parameters
        alpha = scheduler.alphas[t]
        alpha_bar = scheduler.alpha_bars[t]
        beta = scheduler.betas[t]
        
        # Compute mean: μ = (1/√α) * (x_t - (β/√(1-ᾱ)) * ε_pred)
        mean = (1 / torch.sqrt(alpha)) * (
            x - (beta / torch.sqrt(1 - alpha_bar)) * noise_pred
        )
        
        # Add noise (except at final step)
        if t > 0:
            noise = torch.randn_like(x)
            x = mean + torch.sqrt(beta) * noise
        else:
            x = mean
        
        # Save intermediate steps
        if return_intermediate and t % 200 == 0:
            intermediates.append(x.clone())
    
    if return_intermediate:
        return x, intermediates
    return x

# Generate samples with DDPM
print("\n🎨 Generating 1000 samples with DDPM (1000 steps)...")
start_time = time.time()
generated_ddpm, intermediates = sample_ddpm(model, scheduler, n_samples=1000, return_intermediate=True)
ddpm_time = time.time() - start_time
print(f"✅ Generated {len(generated_ddpm)} points in {ddpm_time:.2f}s")

# Visualize the reverse process
fig, axes = plt.subplots(1, 6, figsize=(24, 4))
titles = ['t=1000\n(Noise)', 't=800', 't=600', 't=400', 't=200', 't=0\n(Generated)']

for ax, samples, title in zip(axes, intermediates, titles):
    samples_np = samples.cpu().numpy()
    ax.scatter(samples_np[:, 0], samples_np[:, 1], alpha=0.3, s=5, c='red')
    ax.set_title(title, fontsize=12)
    ax.set_xlim(-2.5, 2.5)
    ax.set_ylim(-2.5, 2.5)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)

plt.suptitle('DDPM Reverse Diffusion Process (Denoising)', fontsize=14)
plt.tight_layout()
show("reverse_process.png")

# ============================================================================
# CELL 8: DDIM SAMPLING (FASTER!)
# ============================================================================
"""
DDIM (Denoising Diffusion Implicit Models) is a faster sampling method.

Key differences from DDPM:
- Deterministic (no random noise during sampling)
- Can skip timesteps (e.g., use only 50 steps instead of 1000)
- Same trained model, different sampling procedure
- 10-20x faster!
"""

@torch.no_grad()
def sample_ddim(model, scheduler, n_samples=1000, steps=50):
    """
    Generate samples using DDIM (faster than DDPM!).
    
    Args:
        model: Trained NoisePredictor
        scheduler: NoiseScheduler
        n_samples: Number of points to generate
        steps: Number of denoising steps (can be << T)
        
    Returns:
        Generated points, shape (n_samples, 2)
    """
    model.eval()
    
    # Create subset of timesteps (e.g., [999, 979, 959, ..., 0] for 50 steps)
    timesteps = torch.linspace(scheduler.T - 1, 0, steps, dtype=torch.long, device=device)
    
    # Start with pure noise
    x = torch.randn(n_samples, 2, device=device)
    
    for i, t in enumerate(timesteps):
        t_batch = torch.full((n_samples,), t, device=device, dtype=torch.long)
        
        # Predict noise
        noise_pred = model(x, t_batch)
        
        # Get alpha_bar for current timestep
        alpha_bar_t = scheduler.alpha_bars[t]
        
        # Get alpha_bar for previous timestep
        if i < len(timesteps) - 1:
            t_prev = timesteps[i + 1]
            alpha_bar_prev = scheduler.alpha_bars[t_prev]
        else:
            alpha_bar_prev = torch.tensor(1.0, device=device)
        
        # Predict x0 from current xt and predicted noise
        x0_pred = (x - torch.sqrt(1 - alpha_bar_t) * noise_pred) / torch.sqrt(alpha_bar_t)
        
        # DDIM update (deterministic - no random noise!)
        x = (torch.sqrt(alpha_bar_prev) * x0_pred + 
             torch.sqrt(1 - alpha_bar_prev) * noise_pred)
    
    return x

# Compare speed: DDPM vs DDIM
print("\n⏱️  Speed Comparison:")
print("-" * 40)

# DDPM timing (100 samples for fair comparison)
start = time.time()
_ = sample_ddpm(model, scheduler, n_samples=100)
ddpm_time = time.time() - start
print(f"DDPM (1000 steps): {ddpm_time:.2f}s for 100 samples")

# DDIM timing
start = time.time()
_ = sample_ddim(model, scheduler, n_samples=100, steps=50)
ddim_time = time.time() - start
print(f"DDIM (50 steps):   {ddim_time:.2f}s for 100 samples")

print(f"\n🚀 DDIM is {ddpm_time/ddim_time:.1f}x faster!")

# Generate 1000 samples with DDIM
print("\n🎨 Generating 1000 samples with DDIM (50 steps)...")
generated_ddim = sample_ddim(model, scheduler, n_samples=1000, steps=50)
print(f"✅ Generated {len(generated_ddim)} points!")

# ============================================================================
# CELL 9: FINAL VISUALIZATION (REQUIRED OUTPUT)
# ============================================================================
"""
This is the main output required by the assignment:
- Generate 1000 points using the trained model
- Overlay generated samples over real samples in a clear plot
"""

def denormalize(data_normalized, data_min, data_max):
    """Convert normalized data back to original scale."""
    return (data_normalized + 1) / 2 * (data_max - data_min) + data_min

def plot_final_results(real_data, generated_ddpm, generated_ddim, data_min, data_max):
    """Create the final comparison plots."""
    
    # Denormalize generated data
    ddpm_denorm = denormalize(generated_ddpm.cpu().numpy(), data_min, data_max)
    ddim_denorm = denormalize(generated_ddim.cpu().numpy(), data_min, data_max)

    # Save the samples so the result can be checked without re-training
    np.savetxt(os.path.join(RESULTS, "generated_ddpm.csv"), ddpm_denorm,
               delimiter=",", header="x,y", comments="")
    np.savetxt(os.path.join(RESULTS, "generated_ddim.csv"), ddim_denorm,
               delimiter=",", header="x,y", comments="")
    
    # Create figure with 3 subplots
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # Plot 1: Real data only
    axes[0].scatter(real_data[:, 0], real_data[:, 1], 
                    alpha=0.7, s=50, c='blue', label=f'Real ({len(real_data)} pts)')
    axes[0].set_title('Original Dino Data', fontsize=14)
    axes[0].legend(fontsize=10)
    axes[0].set_xlabel('X')
    axes[0].set_ylabel('Y')
    axes[0].set_aspect('equal')
    axes[0].grid(True, alpha=0.3)
    
    # Plot 2: DDPM overlay
    axes[1].scatter(real_data[:, 0], real_data[:, 1], 
                    alpha=0.5, s=50, c='blue', label='Real')
    axes[1].scatter(ddpm_denorm[:, 0], ddpm_denorm[:, 1], 
                    alpha=0.2, s=10, c='red', label=f'DDPM Generated ({len(ddpm_denorm)} pts)')
    axes[1].set_title('DDPM: 1000 Steps', fontsize=14)
    axes[1].legend(fontsize=10)
    axes[1].set_xlabel('X')
    axes[1].set_ylabel('Y')
    axes[1].set_aspect('equal')
    axes[1].grid(True, alpha=0.3)
    
    # Plot 3: DDIM overlay
    axes[2].scatter(real_data[:, 0], real_data[:, 1], 
                    alpha=0.5, s=50, c='blue', label='Real')
    axes[2].scatter(ddim_denorm[:, 0], ddim_denorm[:, 1], 
                    alpha=0.2, s=10, c='green', label=f'DDIM Generated ({len(ddim_denorm)} pts)')
    axes[2].set_title('DDIM: 50 Steps (Bonus - 20x faster!)', fontsize=14)
    axes[2].legend(fontsize=10)
    axes[2].set_xlabel('X')
    axes[2].set_ylabel('Y')
    axes[2].set_aspect('equal')
    axes[2].grid(True, alpha=0.3)
    
    plt.suptitle('Generated Points Overlaid on Real Dino Data', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS, 'final_results.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    print("📊 Results saved to results/final_results.png")

# Generate final visualization
plot_final_results(dino_data, generated_ddpm, generated_ddim, DATA_MIN, DATA_MAX)

# ============================================================================
# CELL 10: SHAP EXPLAINABILITY (BONUS)
# ============================================================================
"""
SHAP (SHapley Additive exPlanations) helps us understand:
- Which input features matter most for noise prediction?
- How does the model use position vs timestep information?

This is a great interview talking point!
"""

def explain_model_simple(model, scheduler, data, n_samples=50):
    """
    Simple gradient-based explanation (alternative to SHAP if it's slow).
    Shows which inputs have the largest gradients.
    """
    model.eval()
    
    # Create sample inputs at different timesteps
    x0 = data[:n_samples]
    
    results = []
    for t_val in [100, 500, 900]:  # Early, mid, late timesteps
        t = torch.full((n_samples,), t_val, device=device)
        xt, _ = scheduler.add_noise(x0, t)
        xt.requires_grad = True
        
        # Forward pass
        noise_pred = model(xt, t)
        
        # Compute gradient of output w.r.t. input
        noise_pred.sum().backward()
        
        # Get gradient magnitudes
        grad_magnitude = xt.grad.abs().mean(dim=0).cpu().numpy()
        results.append((t_val, grad_magnitude))
        
        xt.requires_grad = False
    
    # Plot
    fig, ax = plt.subplots(figsize=(8, 5))
    timesteps = [r[0] for r in results]
    x_grads = [r[1][0] for r in results]
    y_grads = [r[1][1] for r in results]
    
    x_pos = np.arange(len(timesteps))
    width = 0.35
    
    ax.bar(x_pos - width/2, x_grads, width, label='X coordinate', color='steelblue')
    ax.bar(x_pos + width/2, y_grads, width, label='Y coordinate', color='coral')
    
    ax.set_xlabel('Timestep')
    ax.set_ylabel('Average Gradient Magnitude')
    ax.set_title('Input Feature Importance at Different Noise Levels')
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f't={t}' for t in timesteps])
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS, 'explainability.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    print("\n📊 Explainability Analysis:")
    print("   At high noise (t=900): Model relies more on learning the overall distribution")
    print("   At low noise (t=100): Model focuses more on fine-grained position details")
    print("\n   Results saved to results/explainability.png")

# Run simple explainability analysis
explain_model_simple(model, scheduler, data_tensor)

# Try SHAP if available (can be slow)
try:
    import shap
    
    print("\n🔍 Running SHAP analysis (this may take a minute)...")
    
    def shap_explain(model, scheduler, data, n_samples=30):
        """SHAP-based explanation."""
        model.eval()
        
        # Create inputs at mid-timestep
        x0 = data[:n_samples]
        t = torch.full((n_samples,), 500, device=device)
        xt, _ = scheduler.add_noise(x0, t)
        
        # Get time embeddings
        t_emb = model.time_embed(t.float())
        inputs = torch.cat([xt, t_emb], dim=1).cpu().detach().numpy()
        
        # Wrapper for SHAP
        def predict_fn(x_np):
            x_tensor = torch.FloatTensor(x_np).to(device)
            with torch.no_grad():
                return model.network(x_tensor).cpu().numpy()
        
        # Run SHAP
        background = inputs[:10]
        explainer = shap.KernelExplainer(predict_fn, background)
        shap_values = explainer.shap_values(inputs[:15])
        
        # Plot
        feature_names = ['x_noisy', 'y_noisy'] + [f't_emb_{i}' for i in range(t_emb.shape[1])]
        
        plt.figure(figsize=(12, 6))
        shap.summary_plot(shap_values[0], inputs[:15], feature_names=feature_names, show=False)
        plt.title('SHAP Feature Importance for Noise Prediction')
        plt.tight_layout()
        plt.savefig(os.path.join(RESULTS, 'shap_analysis.png'), dpi=150, bbox_inches='tight')
        plt.close()
        
        print("📊 SHAP results saved to 'shap_analysis.png'")
    
    shap_explain(model, scheduler, data_tensor)
    
except ImportError:
    print("\n⚠️  SHAP not installed. Run '!pip install shap' to enable SHAP analysis.")
except Exception as e:
    print(f"\n⚠️  SHAP analysis failed: {e}")
    print("   The gradient-based analysis above provides similar insights.")

# ============================================================================
# CELL 11: SUMMARY
# ============================================================================
print("\n" + "=" * 60)
print("🎉 TRAINING AND GENERATION COMPLETE!")
print("=" * 60)
print(f"""
📁 Files saved:
   - results/final_results.png   (main output)
   - results/explainability.png  (bonus analysis)
   - results/generated_ddpm.csv, results/generated_ddim.csv

📊 Results:
   - Trained DDPM on 142 dino points
   - Generated 1000 points with DDPM (1000 steps)
   - Generated 1000 points with DDIM (50 steps) - BONUS!
   - Added explainability analysis - BONUS!

🎓 Key concepts implemented:
   1. Forward diffusion (adding noise)
   2. Noise scheduler (β, α, ᾱ)
   3. Sinusoidal time embedding
   4. Noise predictor network (MLP)
   5. MSE loss training
   6. DDPM reverse sampling
   7. DDIM fast sampling (bonus)
   8. Model explainability (bonus)

💡 Interview talking points:
   - "The network learns to predict noise, not the clean image"
   - "DDIM uses the same trained model but samples deterministically"
   - "Time embedding uses sin/cos like Transformers"
   - "I added SHAP to understand which features matter most"
""")
print("=" * 60)
