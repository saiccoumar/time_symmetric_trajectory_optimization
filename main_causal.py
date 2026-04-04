#!/usr/bin/env python3
"""
Causal embedding training with trajectory supervision.
"""
import argparse
import datetime
import json
import os

import numpy as np
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

import causal_models
from causal_datasets import CausalPathsDataset, collate_causal_batch, speed_field
from datasets import load_binary_image
from utils import is_it_time_yet


def parse_args():
    parser = argparse.ArgumentParser(description='Train causal trajectory embedding model')
    
    # Core parameters
    parser.add_argument('--map', type=str, default='maps/u.png', help='input maze')
    parser.add_argument('--epochs', type=int, default=10000, help='Number of epochs')
    parser.add_argument('--load', type=str, default=None, help='load checkpoint from .pth')
    parser.add_argument('--lr', type=float, default=1e-3, help='learning rate')
    parser.add_argument('--batch', type=int, default=64, help='batch size')
    parser.add_argument('--emb_size', type=int, default=20, help='embedding size')
    parser.add_argument('--hidden_dim', type=int, default=128, help='hidden dimension')
    parser.add_argument('--num_layers', type=int, default=4, help='transformer layers')
    parser.add_argument('--num_heads', type=int, default=4, help='attention heads')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='weight decay')
    
    # Loss weights
    parser.add_argument('--time_weight', type=float, default=1.0, help='time loss weight')
    parser.add_argument('--smoothness_weight', type=float, default=0.1, help='smoothness loss weight')
    parser.add_argument('--velocity_weight', type=float, default=0.01, help='velocity loss weight')
    parser.add_argument('--reverse_penalty_weight', type=float, default=10.0, help='reverse penalty weight')
    
    # Model choice
    parser.add_argument('--model', type=str, default='CausalEmbedder', help='model class name')
    parser.add_argument('--device', type=str, default='cuda', help='device')
    
    # Checkpointing
    parser.add_argument('--save_folder', type=str, default='checkpoints', help='checkpoints folder')
    parser.add_argument('--save_every', type=str, default='60sec', help='save frequency')
    
    # Visualization
    parser.add_argument('--vis', default='never', type=str, help='visualize periodically ("20sec" or "never")')
    parser.add_argument('--infer', action='store_true', help='View outputs of model loaded with --load')
    
    return parser.parse_args()


def main():
    args = parse_args()
    run_name = datetime.datetime.now().strftime('%b%d_%H.%M.%S')
    
    device = args.device if torch.cuda.is_available() and args.device != 'cpu' else 'cpu'
    
    # Load data
    workspace = load_binary_image(args.map)
    speed = speed_field(workspace)
    h, w = workspace.shape
    max_time = np.sqrt(h**2 + w**2) * 2
    
    dataset = CausalPathsDataset(workspace, speed, max_travel_time=max_time)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch,
        shuffle=True,
        collate_fn=collate_causal_batch,
        num_workers=4,
    )
    
    # Create models
    embedder = causal_models.CausalEmbedder(
        position_dim=2,
        hidden_dim=args.hidden_dim,
        embedding_dim=args.emb_size,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
    ).to(device)
    
    trajectory_predictor = causal_models.CausalTrajectoryPredictor(
        embedding_dim=args.emb_size,
        hidden_dim=args.hidden_dim,
    ).to(device)
    
    # Load checkpoint if provided
    start_step = 0
    if args.load is not None:
        checkpoint = torch.load(args.load, map_location=device)
        embedder.load_state_dict(checkpoint['embedder_state_dict'])
        trajectory_predictor.load_state_dict(checkpoint['trajectory_predictor_state_dict'])
        start_step = checkpoint.get('step', 0)
        print(f"Loaded checkpoint from {args.load}")
    
    # Loss and optimizer
    criterion = causal_models.CausalMetricLoss(
        embedder=embedder,
        time_weight=args.time_weight,
        smoothness_weight=args.smoothness_weight,
        velocity_weight=args.velocity_weight,
        reverse_penalty_weight=args.reverse_penalty_weight,
    )
    
    optimizer = optim.AdamW(
        list(embedder.parameters()) + list(trajectory_predictor.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    
    writer = SummaryWriter(f'runs/{run_name}')
    
    # Inference-only mode should not run training first.
    if args.infer:
        print("Running inference mode...")
        while True:
            visualize_embedding(embedder, trajectory_predictor, workspace, device, start_step)

    step = start_step
    for epoch in range(args.epochs):
        for batch in dataloader:
            optimizer.zero_grad()
            
            start_positions = batch['start_position'].to(device)
            goal_positions = batch['goal_position'].to(device)
            start_times = batch['start_time'].to(device)
            goal_times = batch['goal_time'].to(device)
            trajectory_positions = batch['trajectory_positions'].to(device)
            
            batch_size = start_positions.shape[0]
            seq_len = trajectory_positions.shape[1]
            assert start_positions.shape[1] == 2 and goal_positions.shape[1] == 2
            assert start_times.shape[1] == 1 and goal_times.shape[1] == 1
            assert trajectory_positions.shape[2] == 2
            
            # Encode start and goal
            start_emb, goal_emb = embedder.encode_start_goal(
                start_positions, start_times,
                goal_positions, goal_times,
            )
            
            # Generate time sequence
            times = torch.linspace(0, 1, seq_len, device=device).unsqueeze(0).expand(batch_size, -1).unsqueeze(-1)
            
            # Predict trajectory
            predicted_trajectory = trajectory_predictor(start_emb, goal_emb, times)
            
            # Compute loss
            losses = criterion(
                start_emb, goal_emb,
                start_times, goal_times,
                predicted_trajectory,
                trajectory_positions,
            )
            
            loss = losses['total']
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(embedder.parameters()) + list(trajectory_predictor.parameters()),
                max_norm=1.0,
            )
            optimizer.step()
            
            if step % 100 == 0:
                print(
                    f"Step {step}/{args.epochs}: "
                    f"Total={loss.item():.4f}, "
                    f"Time={losses['time_loss'].item():.4f}, "
                    f"Smooth={losses['smoothness_loss'].item():.4f}, "
                    f"Vel={losses['velocity_loss'].item():.4f}, "
                    f"RevPen={losses['reverse_penalty'].item():.4f}"
                )
                
                writer.add_scalar('Loss/total', loss.item(), step)
                writer.add_scalar('Loss/time', losses['time_loss'].item(), step)
                writer.add_scalar('Loss/smoothness', losses['smoothness_loss'].item(), step)
                writer.add_scalar('Loss/velocity', losses['velocity_loss'].item(), step)
                writer.add_scalar('Loss/reverse_penalty', losses['reverse_penalty'].item(), step)
                writer.add_scalar('Learning_rate', args.lr, step)
            
            # Visualization
            if args.vis != 'never' and is_it_time_yet('visualize', args.vis) and step > 0:
                visualize_embedding(embedder, trajectory_predictor, workspace, device, step)
            
            # Save checkpoint
            if step % 1000 == 0 or is_it_time_yet('save', args.save_every):
                save_dict = {
                    'step': step,
                    'embedder_state_dict': embedder.state_dict(),
                    'trajectory_predictor_state_dict': trajectory_predictor.state_dict(),
                    'args': vars(args),
                }
                
                save_path = f"{args.save_folder}/causal_{run_name}_steps{step}.pth"
                torch.save(save_dict, save_path)
                print(f"Saved to {save_path}")
            
            step += 1
            if step >= args.epochs:
                break
        
        if step >= args.epochs:
            break
    
    # Final save
    save_dict = {
        'step': step,
        'embedder_state_dict': embedder.state_dict(),
        'trajectory_predictor_state_dict': trajectory_predictor.state_dict(),
        'args': vars(args),
    }
    save_path = f"{args.save_folder}/causal_{run_name}_final.pth"
    torch.save(save_dict, save_path)
    print(f"Final model saved to {save_path}")
    
def visualize_embedding(embedder, trajectory_predictor, workspace, device, step):
    """Visualize embedding space and predicted trajectories."""
    import matplotlib.pyplot as plt
    
    h, w = workspace.shape
    
    # Sample a start point
    freespace = np.where(workspace == False)
    if len(freespace[0]) == 0:
        return
    
    idx = np.random.randint(0, len(freespace[0]))
    start_y, start_x = freespace[0][idx], freespace[1][idx]
    start_norm = np.array([[start_y / h, start_x / w]], dtype=np.float32)
    
    # Sample a goal point
    idx = np.random.randint(0, len(freespace[0]))
    goal_y, goal_x = freespace[0][idx], freespace[1][idx]
    goal_norm = np.array([[goal_y / h, goal_x / w]], dtype=np.float32)
    
    with torch.no_grad():
        start_t = torch.from_numpy(start_norm).to(device)
        goal_t = torch.from_numpy(goal_norm).to(device)
        
        # Encode
        start_emb, goal_emb = embedder.encode_start_goal(
            start_t, torch.zeros(1, 1, device=device),
            goal_t, torch.ones(1, 1, device=device),
        )
        
        # Predict trajectory
        times = torch.linspace(0, 1, 20, device=device).unsqueeze(0).unsqueeze(-1)
        pred_traj = trajectory_predictor(start_emb, goal_emb, times)
        
        # Predict distance field
        step_vis = 50
        y_coords = np.linspace(0, 1 - 1e-4, step_vis)
        x_coords = np.linspace(0, 1 - 1e-4, step_vis)
        yy, xx = np.meshgrid(y_coords, x_coords, indexing='ij')
        grid = np.stack([yy.reshape(-1), xx.reshape(-1)], axis=1)
        
        goal_expand = torch.from_numpy(goal_norm).repeat(len(grid), 1).to(device)
        start_expand = torch.from_numpy(start_norm).repeat(len(grid), 1).to(device)
        
        times_grid = torch.zeros(len(grid), 1, device=device)
        grid_emb, _ = embedder.encode_start_goal(
            start_expand, times_grid,
            goal_expand, torch.ones(len(grid), 1, device=device),
        )
        
        dists = torch.norm(grid_emb - start_emb, dim=-1).cpu().numpy()
        field = dists.reshape(step_vis, step_vis)
    
    plt.cla()
    plt.imshow(field, cmap='viridis')
    plt.title(f'Embedding distance field (step {step})')
    plt.colorbar()
    plt.tight_layout()
    plt.pause(0.001)


if __name__ == '__main__':
    main()
