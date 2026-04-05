import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalEmbedder(nn.Module):
    """
    Causal trajectory encoder that processes (position, time) sequences.
    Uses a transformer with causal masking to ensure temporal order is preserved.
    """
    
    def __init__(
        self,
        position_dim: int = 2,
        hidden_dim: int = 128,
        embedding_dim: int = 20,
        num_layers: int = 4,
        num_heads: int = 4,
        time_dim: int = 32,
        use_time_encoding: bool = True,
    ):
        super().__init__()
        
        self.position_dim = position_dim
        self.hidden_dim = hidden_dim
        self.embedding_dim = embedding_dim
        self.time_dim = time_dim
        self.use_time_encoding = use_time_encoding
        
        # Position encoder: projects 2D coordinates to hidden dimension
        self.pos_encoder = nn.Sequential(
            nn.Linear(position_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        
        # Time encoder: encodes temporal information
        if use_time_encoding:
            self.time_encoder = nn.Sequential(
                nn.Linear(1, time_dim // 2),
                nn.LayerNorm(time_dim // 2),
                nn.ReLU(),
                nn.Linear(time_dim // 2, time_dim),
                nn.LayerNorm(time_dim),
                nn.ReLU(),
            )
        else:
            self.time_encoder = None
        
        # Fusion: combine position and time features
        fusion_input_dim = hidden_dim + (time_dim if use_time_encoding else 0)
        self.fusion = nn.Sequential(
            nn.Linear(fusion_input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        
        # Causal transformer for trajectory processing
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=0.1,
            activation='relu',
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Output projection to embedding space
        self.proj = nn.Sequential(
            nn.Linear(hidden_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
        )
        
        # Positional encoding for sequence positions
        self.register_buffer(
            'positional_encoding',
            self._create_positional_encoding(1000, hidden_dim),
            persistent=False,
        )
    
    def _create_positional_encoding(self, max_len: int, d_model: int) -> torch.Tensor:
        """Create sinusoidal positional encoding."""
        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model)
        )
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe
    
    def forward(
        self,
        positions: torch.Tensor,
        times: torch.Tensor = None,
        mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Process trajectory sequence with causal attention.
        
        Args:
            positions: (batch, seq_len, position_dim) normalized positions in [0,1]
            times: (batch, seq_len, 1) normalized times in [0,1] (optional)
            mask: (batch, seq_len) False for valid, True for padding
        
        Returns:
            embeddings: (batch, seq_len, embedding_dim) per-timestep embeddings
        """
        batch_size, seq_len, _ = positions.shape
        
        # Encode position features
        pos_features = self.pos_encoder(positions)
        
        # Add time features if enabled
        if self.use_time_encoding and times is not None:
            time_features = self.time_encoder(times)
            combined = torch.cat([pos_features, time_features], dim=-1)
        else:
            combined = pos_features
        
        combined = self.fusion(combined)
        
        # Add positional encoding for sequence positions
        if seq_len < self.positional_encoding.size(0):
            pos_enc = self.positional_encoding[:seq_len, :].unsqueeze(0)
        else:
            pos_enc = self._create_positional_encoding(seq_len, self.hidden_dim).unsqueeze(0)
        combined = combined + pos_enc.to(combined.device)
        
        # Causal transformer (self-attention with causal mask)
        causal_mask = self._generate_causal_mask(seq_len).to(combined.device)
        output = self.transformer(combined, mask=causal_mask, src_key_padding_mask=mask)
        
        # Project to embedding space
        embeddings = self.proj(output)
        
        return embeddings
    
    def _generate_causal_mask(self, seq_len: int) -> torch.Tensor:
        """Generate causal attention mask."""
        mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1)
        mask = mask.masked_fill(mask == 1, float('-inf'))
        return mask
    
    def encode_start_goal(
        self,
        start_positions: torch.Tensor,
        start_times: torch.Tensor,
        goal_positions: torch.Tensor,
        goal_times: torch.Tensor,
    ) -> tuple:
        """
        Encode start and goal states for trajectory planning.
        
        Args:
            start_positions: (batch, 2) start coordinates
            start_times: (batch, 1) start times
            goal_positions: (batch, 2) goal coordinates
            goal_times: (batch, 1) goal times
        
        Returns:
            (start_embedding, goal_embedding)
        """
        # Build a 2-step sequence [start, goal] in raw coordinate space.
        # `forward` handles position/time encoding internally.
        combined_seq = torch.stack([start_positions, goal_positions], dim=1)

        # Build matching time sequence when temporal encoding is enabled.
        combined_time = torch.stack([start_times, goal_times], dim=1)

        # Process through transformer
        embeddings = self.forward(combined_seq, combined_time if self.use_time_encoding else None)
        
        return embeddings[:, 0, :], embeddings[:, 1, :]


class CausalTrajectoryPredictor(nn.Module):
    """
    Predicts trajectories from start to goal using causal embeddings.
    """
    
    def __init__(
        self,
        embedding_dim: int = 20,
        hidden_dim: int = 128,
        position_dim: int = 2,
        max_seq_len: int = 50,
    ):
        super().__init__()
        
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.position_dim = position_dim
        self.max_seq_len = max_seq_len
        
        # Decoder network
        self.decoder = nn.Sequential(
            nn.Linear(embedding_dim * 2 + 1, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, position_dim),
            nn.Sigmoid(),
        )
        
        # Velocity predictor for time parametrization
        self.velocity_pred = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Softplus(),
        )
    
    def forward(
        self,
        start_embedding: torch.Tensor,
        goal_embedding: torch.Tensor,
        times: torch.Tensor,
    ) -> torch.Tensor:
        """
        Decode trajectory at specified times.
        
        Args:
            start_embedding: (batch, embedding_dim)
            goal_embedding: (batch, embedding_dim)
            times: (batch, seq_len, 1) normalized times in [0,1]
        
        Returns:
            positions: (batch, seq_len, position_dim) predicted positions
        """
        batch_size, seq_len, _ = times.shape
        
        # Concatenate start, goal, and time info
        start_expand = start_embedding.unsqueeze(1).expand(-1, seq_len, -1)
        goal_expand = goal_embedding.unsqueeze(1).expand(-1, seq_len, -1)
        deco_input = torch.cat([start_expand, goal_expand, times], dim=-1)
        
        # Flatten for prediction
        deco_flat = deco_input.view(batch_size * seq_len, -1)
        pos_flat = self.decoder(deco_flat)
        positions = pos_flat.view(batch_size, seq_len, self.position_dim)
        
        return positions
    
    def predict_trajectory(
        self,
        start_embedding: torch.Tensor,
        goal_embedding: torch.Tensor,
        num_points: int = 20,
    ) -> torch.Tensor:
        """
        Generate complete trajectory from start to goal.
        
        Args:
            start_embedding: (batch, embedding_dim)
            goal_embedding: (batch, embedding_dim)
            num_points: number of trajectory points
        
        Returns:
            trajectory: (batch, num_points, position_dim)
        """
        batch_size = start_embedding.shape[0]
        
        # Linear interpolation of time
        times = torch.linspace(0, 1, num_points, device=start_embedding.device)
        times = times.unsqueeze(0).expand(batch_size, -1).unsqueeze(-1)
        
        return self.forward(start_embedding, goal_embedding, times)


class TrajectoryScorer(nn.Module):
    """
    Scores trajectories for optimization.
    Takes a full trajectory and outputs a scalar cost (lower is better).
    Uses the embedding metric to provide gradient information.
    """
    
    def __init__(
        self,
        embedder: CausalEmbedder,
        embedding_dim: int = None,
        hidden_dim: int = 128,
    ):
        super().__init__()
        
        self.embedder = embedder
        if embedding_dim is None:
            embedding_dim = embedder.embedding_dim
        self.embedding_dim = embedding_dim
        
        # Features from embedded trajectory
        feature_dim = embedding_dim * 6  # start + goal + mean + std + min + max
        
        self.scorer = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),  # Scalar score (cost, lower=better)
        )
        
        # Velocity normalization
        self.vel_norm = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Softplus(),
        )
    
    def forward(self, trajectory: torch.Tensor) -> torch.Tensor:
        """
        Score a trajectory: [batch, seq, 2] → [batch, 1]
        Lower score = better trajectory.
        """
        batch_size, seq_len, _ = trajectory.shape
        
        # Encode all points in trajectory
        times = torch.linspace(0, 1, seq_len, device=trajectory.device).unsqueeze(0).unsqueeze(-1)
        times = times.expand(batch_size, -1, -1)
        
        all_embeddings = self.embedder(trajectory, times)
        
        # Extract features
        start_emb = all_embeddings[:, 0, :]           # [batch, emb]
        goal_embedding = all_embeddings[:, -1, :]           # [batch, emb]
        
        # Statistics over trajectory
        mean_emb = all_embeddings.mean(dim=1)         # [batch, emb]
        std_emb = all_embeddings.std(dim=1)           # [batch, emb]
        min_emb = all_embeddings.min(dim=1).values    # [batch, emb]
        max_emb = all_embeddings.max(dim=1).values    # [batch, emb]
        
        # Concatenate all features
        features = torch.cat([
            start_emb,
            goal_embedding,
            mean_emb,
            std_emb,
            min_emb,
            max_emb,
        ], dim=-1)
        
        # Score
        score = self.scorer(features)
        
        return score
    
    def get_trajectory_gradient(self, trajectory: torch.Tensor) -> torch.Tensor:
        """
        Compute gradient of score w.r.t. trajectory positions.
        Used for gradient-based optimization.
        """
        trajectory.requires_grad_(True)
        score = self.forward(trajectory)
        
        # Backward to get gradient
        grad = torch.autograd.grad(
            outputs=score.sum(),
            inputs=trajectory,
            create_graph=False,
            retain_graph=False,
        )[0]
        
        return grad.detach()


class CausalMetricLoss(nn.Module):
    """
    Loss function for causal trajectory embedding.
    Enforces temporal ordering and physical plausibility.
    """
    
    def __init__(
        self,
        embedder: CausalEmbedder = None,
        time_weight: float = 1.0,
        smoothness_weight: float = 0.1,
        velocity_weight: float = 0.01,
        reverse_penalty_weight: float = 10.0,
        embedding_smoothness_weight: float = 0.01,
        latent_path_weight: float = 0.1,
        latent_goal_weight: float = 0.1,
        scorer_weight: float = 0.0,
    ):
        super().__init__()

        self.embedder = embedder
        self.time_weight = time_weight
        self.smoothness_weight = smoothness_weight
        self.velocity_weight = velocity_weight
        self.latent_path_weight = latent_path_weight
        self.latent_goal_weight = latent_goal_weight
        self.scorer_weight = scorer_weight
        self.reverse_penalty_weight = reverse_penalty_weight
        self.embedding_smoothness_weight = embedding_smoothness_weight
    
    def forward(
        self,
        start_embedding: torch.Tensor,
        goal_embedding: torch.Tensor,
        start_time: torch.Tensor,
        goal_time: torch.Tensor,
        predicted_trajectory: torch.Tensor,
        gt_trajectory: torch.Tensor = None,
    ) -> dict:
        """
        Compute causal trajectory loss.
        
        Returns dict with individual loss components.
        """
        device = start_embedding.device
        batch_size = start_embedding.shape[0]
        
        # Basic tensor contracts expected by this loss.
        assert start_embedding.ndim == 2 and goal_embedding.ndim == 2
        assert start_time.ndim == 2 and goal_time.ndim == 2
        assert predicted_trajectory.ndim == 3

        # Time loss: embedding distance should match elapsed time
        elapsed_time = (goal_time - start_time).abs().squeeze(-1)
        embedding_dist = torch.norm(start_embedding - goal_embedding, dim=-1)
        
        time_loss = F.mse_loss(embedding_dist, elapsed_time)
        
        # Smoothness loss: penalize jagged trajectories in config space
        if predicted_trajectory.size(1) >= 3:
            second_diff = predicted_trajectory[:, 2:] - 2 * predicted_trajectory[:, 1:-1] + predicted_trajectory[:, :-2]
            smoothness_loss = second_diff.pow(2).mean()
        else:
            smoothness_loss = torch.tensor(0.0, device=device)
        
        # Velocity loss: encourage constant velocity in embedding space
        if predicted_trajectory.size(1) > 1:
            velocities = torch.norm(predicted_trajectory[:, 1:] - predicted_trajectory[:, :-1], dim=-1)
            mean_velocity = velocities.mean(dim=1, keepdim=True)
            velocity_loss = F.mse_loss(velocities, mean_velocity.expand_as(velocities))
        else:
            velocity_loss = torch.tensor(0.0, device=device)
        
        # Reverse-time penalty is directional over time while preserving symmetric metric distance.
        # Enforce that sampled pairs follow start_time <= goal_time and that endpoint ordering of
        # predicted trajectories matches supervision better than the reversed endpoint assignment.
        time_order_violation = F.relu((start_time - goal_time).squeeze(-1) + 1e-6)
        reverse_penalty = time_order_violation.mean()

        if gt_trajectory is not None and gt_trajectory.size(1) >= 2:
            pred_first = predicted_trajectory[:, 0, :]
            pred_last = predicted_trajectory[:, -1, :]
            gt_first = gt_trajectory[:, 0, :]
            gt_last = gt_trajectory[:, -1, :]

            endpoint_forward = (pred_first - gt_first).pow(2).sum(dim=-1) + (pred_last - gt_last).pow(2).sum(dim=-1)
            endpoint_reversed = (pred_first - gt_last).pow(2).sum(dim=-1) + (pred_last - gt_first).pow(2).sum(dim=-1)
            reverse_penalty = reverse_penalty + F.relu(endpoint_forward - endpoint_reversed + 1e-4).mean()
        
        # Embedding smoothness: encourage smooth embeddings along trajectory
        if self.embedder is not None and gt_trajectory is not None and gt_trajectory.size(1) >= 3:
            gt_times = torch.linspace(0, 1, gt_trajectory.size(1), device=device).unsqueeze(0).unsqueeze(-1)
            gt_times = gt_times.expand(batch_size, -1, -1)
            gt_emb = self.embedder(gt_trajectory, gt_times)
            emb_second_diff = gt_emb[:, 2:] - 2 * gt_emb[:, 1:-1] + gt_emb[:, :-2]
            embedding_smoothness = emb_second_diff.pow(2).mean()
        else:
            embedding_smoothness = torch.tensor(0.0, device=device)
        
        
        # Latent path energy loss: encourage smooth latent trajectories
        latent_path_loss = torch.tensor(0.0, device=device)
        if self.latent_path_weight > 0 and predicted_trajectory.size(1) > 1:
            times = torch.linspace(0, 1, predicted_trajectory.size(1), device=device).unsqueeze(0).unsqueeze(-1)
            times = times.expand(batch_size, -1, -1)
            pred_emb = self.embedder(predicted_trajectory, times)
            latent_segments = pred_emb[:, 1:] - pred_emb[:, :-1]
            latent_path_loss = torch.norm(latent_segments, p=2, dim=-1).mean()
        
        # Latent goal alignment loss: pull final latent to goal latent
        latent_goal_loss = torch.tensor(0.0, device=device)
        if self.latent_goal_weight > 0:
            final_pred_positions = predicted_trajectory[:, -1:, :]  # [batch, 1, 2]
            final_pred_times = torch.ones(batch_size, 1, 1, device=device)  # [batch, 1, 1]
            final_pred_emb_encoded = self.embedder(final_pred_positions, final_pred_times)
            final_pred_emb_flat = final_pred_emb_encoded[:, 0, :]
            latent_goal_loss = torch.norm(final_pred_emb_flat - goal_embedding, dim=-1).mean()
        # Scorer weighted loss
        scorer_loss = torch.tensor(0.0, device=device)
        if self.scorer_weight > 0 and hasattr(self, 'trajectory_scorer') and self.trajectory_scorer is not None:
            scorer_loss = self.trajectory_scorer(predicted_trajectory).mean()
        # Total loss
        total_loss = (
            self.time_weight * time_loss +
            self.smoothness_weight * smoothness_loss +
            self.velocity_weight * velocity_loss +
            self.reverse_penalty_weight * reverse_penalty +
            self.latent_path_weight * latent_path_loss +
            self.latent_goal_weight * latent_goal_loss +
            self.scorer_weight * scorer_loss +
            self.embedding_smoothness_weight * embedding_smoothness
        )
        
        return {
            'time_loss': time_loss,
            'smoothness_loss': smoothness_loss,
            'velocity_loss': velocity_loss,
            'reverse_penalty': reverse_penalty,
            'embedding_smoothness': embedding_smoothness,
            'latent_path_loss': latent_path_loss,
            'latent_goal_loss': latent_goal_loss,
            'scorer_loss': scorer_loss,
            'total': total_loss,
        }


class CausalEmbedderWithDecoder(CausalEmbedder):
    """
    Causal embedder with optional decoder for trajectory reconstruction.
    """
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        
        self.decoder = nn.Sequential(
            nn.Linear(kwargs['embedding_dim'], kwargs['hidden_dim']),
            nn.ReLU(),
            nn.Linear(kwargs['hidden_dim'], kwargs['hidden_dim']),
            nn.ReLU(),
            nn.Linear(kwargs['hidden_dim'], kwargs['position_dim']),
            nn.Sigmoid(),
        )
    
    def decode(self, embedding: torch.Tensor) -> torch.Tensor:
        """Decode embedding back to position."""
        return self.decoder(embedding)


class DifferentiableMetricField(nn.Module):
    """
    Differentiable metric field for gradient-based optimization.
    Computes distance field from every point to goal.
    """
    
    def __init__(self, embedder: CausalEmbedder, resolution: int = 100):
        super().__init__()
        self.embedder = embedder
        self.resolution = resolution
        
        # Pre-compute grid coordinates
        y_coords = torch.linspace(0, 1-1e-4, resolution)
        x_coords = torch.linspace(0, 1-1e-4, resolution)
        yy, xx = torch.meshgrid(y_coords, x_coords, indexing='ij')
        self.register_buffer('grid', torch.stack([yy.flatten(), xx.flatten()], dim=-1), persistent=False)
    
    def forward(self, start_point: torch.Tensor, goal_point: torch.Tensor) -> torch.Tensor:
        """
        Compute differentiable distance field from start to goal.
        
        Args:
            start_point: [2] tensor
            goal_point: [2] tensor
        
        Returns:
            field: [resolution, resolution] differentiable distance field
        """
        # Accept [2] or [1,2] and normalize to [1,2].
        if start_point.ndim == 1:
            start_point = start_point.unsqueeze(0)
        if goal_point.ndim == 1:
            goal_point = goal_point.unsqueeze(0)
        assert start_point.shape[-1] == 2 and goal_point.shape[-1] == 2

        # Build pairwise sequences as expected by CausalEmbedder.forward:
        # each grid point is the sequence start, and the goal is fixed as sequence end.
        n = self.grid.shape[0]
        grid_starts = self.grid.to(start_point.device)
        fixed_goal = goal_point[0:1].expand(n, -1)
        t0 = torch.zeros(n, 1, device=start_point.device)
        t1 = torch.ones(n, 1, device=start_point.device)

        start_emb, goal_embedding = self.embedder.encode_start_goal(
            grid_starts,
            t0,
            fixed_goal,
            t1,
        )

        # Distance-to-goal field over grid starts.
        distances = torch.norm(start_emb - goal_embedding, dim=-1)
        field = distances.reshape(self.resolution, self.resolution)
        
        return field
