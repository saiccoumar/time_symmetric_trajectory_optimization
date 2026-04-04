#!/usr/bin/env python3
import argparse
import datetime
import json
import os

import numpy as np
import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import DataLoader

import causal_models
from causal_datasets import CausalPathsDataset, collate_causal_batch, speed_field
from datasets import load_binary_image
from utils import cartesian_distance, is_it_time_yet


def parse_args():
    parser = argparse.ArgumentParser(description='Train causal trajectory embedding model')
    
    # Data
    parser.add_argument('--map', type=str, default='maps/u.png', help='input maze')
    parser.add_argument('--epochs', type=int, default=5000, help='Number of epochs')
    parser.add_argument('--batch', type=int, default=64, help='batch size')
    parser.add_argument('--emb_size', type=int, default=20, help='embedding size')
    parser.add_argument('--hidden_dim', type=int, default=128, help='hidden dimension')
    parser.add_argument('--num_layers', type=int, default=4, help='transformer layers')
    parser.add_argument('--num_heads', type=int, default=4, help='attention heads')
    
    # Training
    parser.add_argument('--lr', type=float, default=1e-3, help='learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='weight decay')
    parser.add_argument('--time_weight', type=float, default=1.0, help='time loss weight')
    parser.add_argument('--smoothness_weight', type=float, default=0.1, help='smoothness loss weight')
    parser.add_argument('--velocity_weight', type=float, default=0.01, help='velocity loss weight')
    parser.add_argument('--reverse_penalty_weight', type=float, default=10.0, help='reverse penalty weight')
    
    # Checkpointing
    parser.add_argument('--load', type=str, default=None, help='load checkpoint from .pth')
    parser.add_argument('--save_folder', type=str, default='checkpoints', help='checkpoints folder')
    parser.add_argument('--save_every', type=str, default='60sec', help='save frequency')
    parser.add_argument('--save_name', type=str, default='causal_model', help='save name prefix')
    
    # Device
    parser.add_argument('--device', type=str, default='cuda', help='device')
    parser.add_argument('--seed', type=int, default=42, help='random seed')
    
    return parser.parse_args()


def set_seed(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def main():
    args = parse_args()
    set_seed(args.seed)
    
    run_name = datetime.datetime.now().strftime('%b%d_%H.%M.%S')
    device = args.device if torch.cuda.is_available() and args.device != 'cpu' else 'cpu'
    
    # Load data
    workspace = load_binary_image(args.map)
    speed = speed_field(workspace)
    
    # Estimate max travel time
    h, w = workspace.shape
    max_time = np.sqrt(h**2 + w**2) * 2  # Rough upper bound
    
    dataset = CausalPathsDataset(workspace, speed, max_travel_time=max_time)
    dataloader = DataLoader(
        dataset, 
        batch_size=args.batch, 
        shuffle=True, 
        collate_fn=collate_causal_batch,
        num_workers=4,
    )
    
    # Create model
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
    
    # Training loop
    writer = None
    try:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(f'runs/{run_name}')
    except ImportError:
        print("TensorBoard not available, skipping logging")
    
    step = start_step
    for epoch in range(args.epochs):
        for batch in dataloader:
            optimizer.zero_grad()
            
            # Move data to device
            start_positions = batch['start_position'].to(device)
            goal_positions = batch['goal_position'].to(device)
            start_times = batch['start_time'].to(device)
            goal_times = batch['goal_time'].to(device)
            trajectory_positions = batch['trajectory_positions'].to(device)
            
            batch_size = start_positions.shape[0]
            seq_len = trajectory_positions.shape[1]
            
            # Encode start and goal
            start_emb, goal_emb = embedder.encode_start_goal(
                start_positions, start_times,
                goal_positions, goal_times,
            )
            
            # Generate time sequence for trajectory
            times = torch.linspace(0, 1, seq_len, device=device).unsqueeze(0).expand(batch_size, -1).unsqueeze(-1)
            
            # Predict trajectory
            predicted_trajectory = trajectory_predictor(start_emb, goal_emb, times)
            
            # Compute loss
            losses = criterion(
                start_emb, goal_emb,
                start_times, goal_times,
                predicted_trajectory,
            )
            
            loss = losses['total']
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(embedder.parameters()) + list(trajectory_predictor.parameters()),
                max_norm=1.0,
            )
            optimizer.step()
            
            # Logging
            if step % 100 == 0:
                print(
                    f"Step {step}: "
                    f"Total={loss.item():.4f}, "
                    f"Time={losses['time_loss'].item():.4f}, "
                    f"Smooth={losses['smoothness_loss'].item():.4f}, "
                    f"Vel={losses['velocity_loss'].item():.4f}, "
                    f"RevPen={losses['reverse_penalty'].item():.4f}"
                )
            
            if writer is not None:
                writer.add_scalar('Loss/total', loss.item(), step)
                writer.add_scalar('Loss/time', losses['time_loss'].item(), step)
                writer.add_scalar('Loss/smoothness', losses['smoothness_loss'].item(), step)
                writer.add_scalar('Loss/velocity', losses['velocity_loss'].item(), step)
                writer.add_scalar('Loss/reverse_penalty', losses['reverse_penalty'].item(), step)
            
            # Save checkpoint
            if step > 0 and (step % 1000 == 0 or is_it_time_yet('save_counter', args.save_every)):
                save_dict = {
                    'step': step,
                    'embedder_state_dict': embedder.state_dict(),
                    'trajectory_predictor_state_dict': trajectory_predictor.state_dict(),
                    'args': vars(args),
                }
                
                save_path = f"{args.save_folder}/{args.save_name}_{run_name}_steps{step}.pth"
                torch.save(save_dict, save_path)
                print(f"Saved checkpoint to {save_path}")
            
            step += 1
            if step >= args.epochs:
                break
        
        if step >= args.epochs:
            break
    
    if writer is not None:
        writer.close()
    
    # Final save
    save_dict = {
        'step': step,
        'embedder_state_dict': embedder.state_dict(),
        'trajectory_predictor_state_dict': trajectory_predictor.state_dict(),
        'args': vars(args),
    }
    save_path = f"{args.save_folder}/{args.save_name}_{run_name}_final.pth"
    torch.save(save_dict, save_path)
    print(f"Final model saved to {save_path}")


if __name__ == '__main__':
    main()
