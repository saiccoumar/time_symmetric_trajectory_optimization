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
    ):
        super().__init__()
        
        self.position_dim = position_dim
        self.hidden_dim = hidden_dim
        self.embedding_dim = embedding_dim
        self.time_dim = time_dim
        
        # Position encoder
        self.pos_encoder = nn.Sequential(
            nn.Linear(position_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        
        # Time encoder
        self.time_encoder = nn.Sequential(
            nn.Linear(1, time_dim // 2),
            nn.LayerNorm(time_dim // 2),
            nn.ReLU(),
            nn.Linear(time_dim // 2, time_dim),
            nn.LayerNorm(time_dim),
            nn.ReLU(),
        )
        
        # Fusion
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim + time_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        
        # Causal transformer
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
        
        # Output projection
        self.proj = nn.Sequential(
            nn.Linear(hidden_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
        )
        
        self.register_buffer(
            'positional_encoding',
            self._create_positional_encoding(1000, hidden_dim),
            persistent=False,
        )
    
    def _create_positional_encoding(self, max_len: int, d_model: int) -> torch.Tensor:
        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model)
        )
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe
    
    def _encode_positions(self, positions: torch.Tensor) -> torch.Tensor:
        return self.pos_encoder(positions)
    
    def _encode_time(self, times: torch.Tensor) -> torch.Tensor:
        return self.time_encoder(times.unsqueeze(-1))
    
    def forward(
        self,
        positions: torch.Tensor,
        times: torch.Tensor,
        mask: torch.Tensor = None,
    ) -> torch.Tensor:
        batch_size, seq_len, _ = positions.shape
        
        pos_features = self.pos_encoder(positions)
        time_features = self.time_encoder(times)
        
        combined = torch.cat([pos_features, time_features], dim=-1)
        combined = self.fusion(combined)
        
        if seq_len < self.positional_encoding.size(0):
            pos_enc = self.positional_encoding[:seq_len, :].unsqueeze(0)
        else:
            pos_enc = self._create_positional_encoding(seq_len, self.hidden_dim).unsqueeze(0)
        combined = combined + pos_enc.to(combined.device)
        
        output = self.transformer(combined, mask=self._generate_causal_mask(seq_len).to(combined.device))
        embeddings = self.proj(output)
        
        return embeddings
    
    def _generate_causal_mask(self, seq_len: int) -> torch.Tensor:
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
        batch_size = start_positions.shape[0]
        
        start_pos_enc = self.pos_encoder(start_positions)
        start_time_enc = self.time_encoder(start_times)
        start_combined = self.fusion(torch.cat([start_pos_enc, start_time_enc], dim=-1))
        start_pos_enc_batch = start_combined.unsqueeze(1)
        
        goal_pos_enc = self.pos_encoder(goal_positions)
        goal_time_enc = self.time_encoder(goal_times)
        goal_combined = self.fusion(torch.cat([goal_pos_enc, goal_time_enc], dim=-1))
        goal_pos_enc_batch = goal_combined.unsqueeze(1)
        
        start_seq = torch.cat([start_pos_enc_batch, goal_pos_enc_batch], dim=1)
        start_time_seq = torch.cat([start_times.unsqueeze(1), goal_times.unsqueeze(1)], dim=1)
        
        embeddings = self.forward(start_seq, start_time_seq)
        
        return embeddings[:, 0, :], embeddings[:, 1, :]


class CausalTrajectoryPredictor(nn.Module):
    def __init__(
        self,
        embedding_dim: int = 20,
        hidden_dim: int = 128,
        max_seq_len: int = 50,
    ):
        super().__init__()
        
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.max_seq_len = max_seq_len
        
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
            nn.Linear(hidden_dim, 2),
            nn.Sigmoid(),
        )
        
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
        batch_size, seq_len, _ = times.shape
        
        start_expand = start_embedding.unsqueeze(1).expand(-1, seq_len, -1)
        goal_expand = goal_embedding.unsqueeze(1).expand(-1, seq_len, -1)
        deco_input = torch.cat([start_expand, goal_expand, times], dim=-1)
        
        deco_flat = deco_input.view(batch_size * seq_len, -1)
        pos_flat = self.decoder(deco_flat)
        positions = pos_flat.view(batch_size, seq_len, 2)
        
        return positions
    
    def predict_trajectory(
        self,
        start_embedding: torch.Tensor,
        goal_embedding: torch.Tensor,
        num_points: int = 20,
    ) -> torch.Tensor:
        batch_size = start_embedding.shape[0]
        
        times = torch.linspace(0, 1, num_points, device=start_embedding.device)
        times = times.unsqueeze(0).expand(batch_size, -1).unsqueeze(-1)
        
        return self.forward(start_embedding, goal_embedding, times)


class CausalMetricLoss(nn.Module):
    def __init__(
        self,
        time_weight: float = 1.0,
        smoothness_weight: float = 0.1,
        velocity_weight: float = 0.01,
        reverse_penalty_weight: float = 10.0,
    ):
        super().__init__()
        
        self.time_weight = time_weight
        self.smoothness_weight = smoothness_weight
        self.velocity_weight = velocity_weight
        self.reverse_penalty_weight = reverse_penalty_weight
    
    def forward(
        self,
        start_embedding: torch.Tensor,
        goal_embedding: torch.Tensor,
        start_time: torch.Tensor,
        goal_time: torch.Tensor,
        predicted_trajectory: torch.Tensor,
        gt_trajectory: torch.Tensor = None,
        speed_field: torch.Tensor = None,
    ) -> dict:
        device = start_embedding.device
        batch_size = start_embedding.shape[0]
        
        elapsed_time = (goal_time - start_time).abs().squeeze(-1)
        embedding_dist = torch.norm(start_embedding - goal_embedding, dim=-1)
        
        time_loss = F.mse_loss(embedding_dist, elapsed_time)
        
        if predicted_trajectory.size(1) >= 3:
            second_diff = predicted_trajectory[:, 2:] - 2 * predicted_trajectory[:, 1:-1] + predicted_trajectory[:, :-2]
            smoothness_loss = second_diff.pow(2).mean()
        else:
            smoothness_loss = torch.tensor(0.0, device=device)
        
        if predicted_trajectory.size(1) > 1:
            velocities = torch.norm(predicted_trajectory[:, 1:] - predicted_trajectory[:, :-1], dim=-1)
            mean_velocity = velocities.mean(dim=1, keepdim=True)
            velocity_loss = F.mse_loss(velocities, mean_velocity.expand_as(velocities))
        else:
            velocity_loss = torch.tensor(0.0, device=device)
        
        reverse_dist = torch.norm(goal_embedding - start_embedding, dim=-1)
        forward_dist = embedding_dist
        reverse_penalty = F.relu(reverse_dist - forward_dist + 0.1).mean()
        
        total_loss = (
            self.time_weight * time_loss +
            self.smoothness_weight * smoothness_loss +
            self.velocity_weight * velocity_loss +
            self.reverse_penalty_weight * reverse_penalty
        )
        
        return {
            'time_loss': time_loss,
            'smoothness_loss': smoothness_loss,
            'velocity_loss': velocity_loss,
            'reverse_penalty': reverse_penalty,
            'total': total_loss,
        }
