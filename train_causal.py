#!/usr/bin/env python3
"""
Causal embedding training with gradient-descent optimized trajectories.
Now includes trajectory scoring and optimization integration.
"""

import argparse
import datetime
import json
import os

import numpy as np
import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import DataLoader
import time

import causal_models
from causal_datasets import CausalPathsDataset, collate_causal_batch, speed_field
from datasets import load_binary_image


def should_fire_periodically(state, period):
    """
    Match the period semantics used elsewhere in the project:
    - "Nsec" for wall-clock seconds
    - "N" (or int-like) for poll counts
    """
    if period == "never":
        return False
    is_seconds = isinstance(period, str) and "sec" in period
    duration = float(period.replace("sec", "")) if is_seconds else float(period)
    now = time.time()

    if is_seconds:
        last = state.get("last_time")
        if last is None:
            state["last_time"] = now
            return False
        if (now - last) >= duration:
            state["last_time"] = now
            return True
        return False

    count = state.get("count", 0) + 1
    state["count"] = count
    if count >= duration:
        state["count"] = 0
        return True
    return False


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train causal trajectory embedding model"
    )

    # Data
    parser.add_argument("--map", type=str, default="maps/u.png", help="input maze")
    parser.add_argument("--epochs", type=int, default=5000, help="Number of epochs")
    parser.add_argument("--batch", type=int, default=64, help="batch size")
    parser.add_argument("--emb_size", type=int, default=20, help="embedding size")
    parser.add_argument("--hidden_dim", type=int, default=128, help="hidden dimension")
    parser.add_argument("--num_layers", type=int, default=4, help="transformer layers")
    parser.add_argument("--num_heads", type=int, default=4, help="attention heads")

    # Training
    parser.add_argument("--lr", type=float, default=1e-3, help="learning rate")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="weight decay")
    parser.add_argument(
        "--time_weight", type=float, default=1.0, help="time loss weight"
    )
    parser.add_argument(
        "--smoothness_weight", type=float, default=0.1, help="smoothness loss weight"
    )
    parser.add_argument(
        "--velocity_weight", type=float, default=0.01, help="velocity loss weight"
    )
    parser.add_argument(
        "--reverse_penalty_weight",
        type=float,
        default=10.0,
        help="reverse penalty weight",
    )
    parser.add_argument(
        "--latent_path_weight",
        type=float,
        default=0.1,
        help="latent path energy weight",
    )
    parser.add_argument(
        "--latent_goal_weight",
        type=float,
        default=0.1,
        help="latent goal alignment weight",
    )
    parser.add_argument(
        "--scorer_weight",
        type=float,
        default=0.0,
        help="trajectory scorer weight",
    )

    # Trajectory optimization integration
    parser.add_argument(
        "--train_traj_scorer",
        action="store_true",
        help="Train trajectory scorer network",
    )
    parser.add_argument(
        "--scorer_lr", type=float, default=1e-3, help="scorer learning rate"
    )

    # Checkpointing
    parser.add_argument(
        "--load", type=str, default=None, help="load checkpoint from .pth"
    )
    parser.add_argument(
        "--save_folder", type=str, default="checkpoints", help="checkpoints folder"
    )
    parser.add_argument(
        "--save_every", type=str, default="60sec", help="save frequency"
    )
    parser.add_argument(
        "--save_name", type=str, default="causal_model", help="save name prefix"
    )

    # Device
    parser.add_argument("--device", type=str, default="cuda", help="device")
    parser.add_argument("--seed", type=int, default=42, help="random seed")

    return parser.parse_args()


def main():
    args = parse_args()

    run_name = datetime.datetime.now().strftime("%b%d_%H.%M.%S")
    device = (
        args.device if torch.cuda.is_available() and args.device != "cpu" else "cpu"
    )

    # Load data
    workspace = load_binary_image(args.map)
    speed = speed_field(workspace)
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

    # Create embedder
    embedder = causal_models.CausalEmbedder(
        position_dim=2,
        hidden_dim=args.hidden_dim,
        embedding_dim=args.emb_size,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
    ).to(device)

    # Create trajectory predictor
    trajectory_pred = causal_models.CausalTrajectoryPredictor(
        embedding_dim=args.emb_size,
        hidden_dim=args.hidden_dim,
    ).to(device)

    # Create trajectory scorer (for optimization)
    traj_scorer = (
        causal_models.TrajectoryScorer(
            embedder,
            embedding_dim=embedder.embedding_dim,
        ).to(device)
        if args.train_traj_scorer
        else None
    )

    # Load checkpoint if provided
    start_step = 0
    if args.load is not None:
        checkpoint = torch.load(args.load, map_location=device)
        embedder.load_state_dict(checkpoint["embedder_state_dict"])
        trajectory_pred.load_state_dict(checkpoint["trajectory_predictor_state_dict"])
        start_step = checkpoint.get("step", 0)
        if traj_scorer is not None and "traj_scorer_state_dict" in checkpoint:
            traj_scorer.load_state_dict(checkpoint["traj_scorer_state_dict"])
        print(f"Loaded checkpoint from {args.load}")

    # Loss and optimizers
    criterion = causal_models.CausalMetricLoss(
        embedder=embedder,
        time_weight=args.time_weight,
        smoothness_weight=args.smoothness_weight,
        velocity_weight=args.velocity_weight,
        reverse_penalty_weight=args.reverse_penalty_weight,
        latent_path_weight=args.latent_path_weight,
        latent_goal_weight=args.latent_goal_weight,
        scorer_weight=args.scorer_weight,
    )

    # Separate optimizers for different components
    embedder_optimizer = optim.AdamW(
        embedder.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    pred_optimizer = optim.AdamW(
        trajectory_pred.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    scorer_optimizer = (
        optim.AdamW(
            traj_scorer.parameters(),
            lr=args.scorer_lr,
            weight_decay=args.weight_decay,
        )
        if traj_scorer is not None
        else None
    )

    # Training loop
    writer = None
    try:
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(f"runs/{run_name}")
    except ImportError:
        print("TensorBoard not available")

    step = start_step
    save_state = {}
    for epoch in range(args.epochs):
        for batch_idx, batch in enumerate(dataloader):
            embedder_optimizer.zero_grad()
            pred_optimizer.zero_grad()

            start_positions = batch["start_position"].to(device)
            goal_positions = batch["goal_position"].to(device)
            start_times = batch["start_time"].to(device)
            goal_times = batch["goal_time"].to(device)
            gt_trajectory = batch["trajectory_positions"].to(device)

            batch_size = start_positions.shape[0]
            seq_len = gt_trajectory.shape[1]
            assert start_positions.shape[1] == 2 and goal_positions.shape[1] == 2
            assert start_times.shape[1] == 1 and goal_times.shape[1] == 1
            assert gt_trajectory.shape[2] == 2

            # Encode start and goal
            start_emb, goal_emb = embedder.encode_start_goal(
                start_positions,
                start_times,
                goal_positions,
                goal_times,
            )

            # Generate time sequence for trajectory prediction
            times = (
                torch.linspace(0, 1, seq_len, device=device)
                .unsqueeze(0)
                .expand(batch_size, -1)
                .unsqueeze(-1)
            )

            # Predict trajectory
            pred_trajectory = trajectory_pred(start_emb, goal_emb, times)

            # Compute embedding loss
            losses = criterion(
                start_emb,
                goal_emb,
                start_times,
                goal_times,
                pred_trajectory,
                gt_trajectory,
            )

            embedding_loss = losses["total"]
            embedding_loss.backward()
            torch.nn.utils.clip_grad_norm_(embedder.parameters(), max_norm=1.0)
            torch.nn.utils.clip_grad_norm_(trajectory_pred.parameters(), max_norm=1.0)

            embedder_optimizer.step()
            pred_optimizer.step()

            # Train trajectory scorer (separately)
            if traj_scorer is not None and scorer_optimizer is not None:
                scorer_optimizer.zero_grad()

                # Score ground truth trajectories (should be low)
                gt_scores = traj_scorer(gt_trajectory)
                # Score predicted trajectories (should be higher initially)
                pred_scores = traj_scorer(pred_trajectory.detach())

                # Scorer loss: push gt scores down, pred scores up
                scorer_loss = (gt_scores - pred_scores).mean()
                scorer_loss.backward()
                torch.nn.utils.clip_grad_norm_(traj_scorer.parameters(), max_norm=1.0)
                scorer_optimizer.step()

                losses["scorer_loss"] = scorer_loss

            # Logging
            if step % 100 == 0:
                print(
                    f"Step {step}: "
                    f"Total={losses['total'].item():.4f}, "
                    f"Time={losses['time_loss'].item():.4f}, "
                    f"Smooth={losses['smoothness_loss'].item():.4f}, "
                    f"Vel={losses['velocity_loss'].item():.4f}, "
                    f"RevPen={losses['reverse_penalty'].item():.4f}"
                )

                if "scorer_loss" in losses:
                    print(f"  Scorer={losses['scorer_loss'].item():.4f}")

            if writer is not None:
                writer.add_scalar("Loss/total", losses["total"].item(), step)
                writer.add_scalar("Loss/time", losses["time_loss"].item(), step)
                writer.add_scalar(
                    "Loss/smoothness", losses["smoothness_loss"].item(), step
                )
                writer.add_scalar("Loss/velocity", losses["velocity_loss"].item(), step)
                writer.add_scalar(
                    "Loss/reverse_penalty", losses["reverse_penalty"].item(), step
                )
                writer.add_scalar("Learning_rate", args.lr, step)

                if "scorer_loss" in losses:
                    writer.add_scalar("Loss/scorer", losses["scorer_loss"].item(), step)

            # Save checkpoint
            if step % 1000 == 0 or should_fire_periodically(
                save_state, args.save_every
            ):
                save_dict = {
                    "step": step,
                    "embedder_state_dict": embedder.state_dict(),
                    "trajectory_predictor_state_dict": trajectory_pred.state_dict(),
                    "args": vars(args),
                }

                if traj_scorer is not None:
                    save_dict["traj_scorer_state_dict"] = traj_scorer.state_dict()

                save_path = (
                    f"{args.save_folder}/{args.save_name}_{run_name}_steps{step}.pth"
                )
                torch.save(save_dict, save_path)
                print(f"Saved to {save_path}")

            step += 1
            if step >= args.epochs:
                break

        if step >= args.epochs:
            break

    # Final save
    save_dict = {
        "step": step,
        "embedder_state_dict": embedder.state_dict(),
        "trajectory_predictor_state_dict": trajectory_pred.state_dict(),
        "args": vars(args),
    }

    if traj_scorer is not None:
        save_dict["traj_scorer_state_dict"] = traj_scorer.state_dict()

    save_path = f"{args.save_folder}/{args.save_name}_{run_name}_final.pth"
    torch.save(save_dict, save_path)
    print(f"Final model saved to {save_path}")


if __name__ == "__main__":
    main()
