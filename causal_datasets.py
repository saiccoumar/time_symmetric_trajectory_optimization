import numpy as np
import torch
from torch.utils.data import Dataset


class CausalPathsDataset(Dataset):
    """
    Dataset for causal trajectory learning.
    Each sample contains start/goal states with their timestamps.
    """
    
    def __init__(self, workspace, speed_field, max_travel_time=None):
        self.workspace = workspace
        self.speed_field = speed_field
        self.max_travel_time = max_travel_time
        
        # Get all free space points
        freespace = np.where(workspace == False)
        self.free_points = np.stack([freespace[0], freespace[1]], axis=1)
        self.n_free = len(self.free_points)
        
        # Sample size
        self.sample_size = 1000000
    
    def __len__(self):
        return self.sample_size
    
    def __getitem__(self, idx):
        # Sample a start point
        start_idx = np.random.randint(0, self.n_free)
        start_point = self.free_points[start_idx]
        
        # Sample a goal point
        goal_idx = np.random.randint(0, self.n_free)
        goal_point = self.free_points[goal_idx]
        
        # Compute travel time using FMM
        import skfmm
        zero_set = np.ones_like(self.workspace, dtype=int)
        zero_set[start_point[0], start_point[1]] = -1
        
        try:
            tt = skfmm.travel_time(zero_set, self.speed_field, narrow=10, dx=1e-2)
            travel_time = tt[goal_point[0], goal_point[1]]
        except:
            travel_time = 1.0  # Fallback if FMM fails
        
        # Normalize coordinates to [0,1]
        h, w = self.workspace.shape
        start_norm = np.array([start_point[0] / h, start_point[1] / w], dtype=np.float32)
        goal_norm = np.array([goal_point[0] / h, goal_point[1] / w], dtype=np.float32)
        
        # Normalize time to [0,1]
        max_time = max(self.max_travel_time, travel_time) if self.max_travel_time else travel_time
        if max_time > 0:
            travel_time_norm = travel_time / max_time
        else:
            travel_time_norm = 1.0
        
        # Generate trajectory points (for supervised learning)
        num_trajectory_points = 20
        trajectory_norm = self._generate_interpolated_trajectory(
            start_norm, goal_norm, num_trajectory_points
        )
        
        return {
            'start_position': start_norm,
            'goal_position': goal_norm,
            'start_time': np.array([0.0], dtype=np.float32),
            'goal_time': np.array([travel_time_norm], dtype=np.float32),
            'trajectory_positions': trajectory_norm,
        }
    
    def _generate_interpolated_trajectory(self, start, goal, num_points):
        """Generate linearly interpolated trajectory."""
        t = np.linspace(0, 1, num_points, dtype=np.float32).reshape(-1, 1)
        positions = start * (1 - t) + goal * t
        return positions.astype(np.float32)


def collate_causal_batch(batch):
    """
    Collate function for causal trajectory batching.
    
    Returns dict of tensors:
        - start_positions: (batch, 2)
        - goal_positions: (batch, 2)
        - start_times: (batch, 1)
        - goal_times: (batch, 1)
        - trajectory_positions: (batch, seq_len, 2)
    """
    batch_size = len(batch)
    
    start_positions = torch.stack([torch.from_numpy(item['start_position']) for item in batch])
    goal_positions = torch.stack([torch.from_numpy(item['goal_position']) for item in batch])
    start_times = torch.stack([torch.from_numpy(item['start_time']) for item in batch])
    goal_times = torch.stack([torch.from_numpy(item['goal_time']) for item in batch])
    
    # Pad trajectories to same length
    max_seq_len = max(item['trajectory_positions'].shape[0] for item in batch)
    trajectory_list = []
    for item in batch:
        traj = torch.from_numpy(item['trajectory_positions'])
        if traj.size(0) < max_seq_len:
            pad = torch.zeros(max_seq_len - traj.size(0), 2)
            traj = torch.cat([traj, pad], dim=0)
        trajectory_list.append(traj)
    trajectory_positions = torch.stack(trajectory_list)
    
    return {
        'start_position': start_positions,
        'goal_position': goal_positions,
        'start_time': start_times,
        'goal_time': goal_times,
        'trajectory_positions': trajectory_positions,
    }
