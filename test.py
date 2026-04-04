import argparse
import json
import os
import random
from typing import List, Optional, Tuple

import numpy as np
import torch

import models
from datasets import load_binary_image
from models import Embedder


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate whether the learned metric field is usable for goal reaching "
            "with gradient descent and CEM planning."
        )
    )

    parser.add_argument("--load", type=str, required=True, help="Path to .pth checkpoint")
    parser.add_argument("--map", type=str, default=None, help="Optional map override")
    parser.add_argument("--device", type=str, default="cuda", help="Device for inference")

    parser.add_argument("--num_goals", type=int, default=40, help="Number of goals to evaluate")
    parser.add_argument("--seed", type=int, default=123, help="Random seed")

    parser.add_argument("--field_res", type=int, default=96, help="Resolution for generated metric field")
    parser.add_argument("--gd_max_steps", type=int, default=600, help="Max steps for gradient-descent planner")

    parser.add_argument("--cem_horizon", type=int, default=14, help="CEM planning horizon")
    parser.add_argument("--cem_iters", type=int, default=6, help="CEM optimization iterations per control step")
    parser.add_argument("--cem_population", type=int, default=192, help="CEM sampled action sequences")
    parser.add_argument("--cem_elite_frac", type=float, default=0.12, help="CEM elite fraction")
    parser.add_argument("--cem_action_std", type=float, default=0.10, help="Initial CEM action std")
    parser.add_argument("--cem_action_clip", type=float, default=0.12, help="Max per-axis action magnitude")
    parser.add_argument("--cem_exec_steps", type=int, default=180, help="Max executed CEM control steps")

    parser.add_argument(
        "--success_radius_cells",
        type=int,
        default=2,
        help="Success threshold in map cells",
    )

    parser.add_argument(
        "--model",
        type=str,
        default="FullSize",
        help="Model class name, used if checkpoint .args is missing",
    )
    parser.add_argument(
        "--emb_size",
        type=int,
        default=20,
        help="Embedding size, used if checkpoint .args is missing",
    )
    parser.add_argument(
        "--freqs",
        type=int,
        default=7,
        help="Fourier frequencies, used if checkpoint .args is missing",
    )

    cli_args = parser.parse_args()

    args_path = os.path.splitext(cli_args.load)[0] + ".args"
    if os.path.exists(args_path):
        with open(args_path, "rt") as fp:
            saved = json.load(fp)
        ns = argparse.Namespace()
        ns.__dict__.update(saved)
        # Keep CLI values explicit by reparsing with namespace defaults.
        merged = parser.parse_args(namespace=ns)
        return merged

    return cli_args


def resolve_device(requested: str) -> str:
    if requested == "cuda" and not torch.cuda.is_available():
        return "cpu"
    return requested


def load_model_and_map(args: argparse.Namespace):
    device = resolve_device(args.device)

    map_path = args.map if args.map is not None else getattr(args, "map", "maps/maze.png")
    workspace = load_binary_image(map_path)

    embedder = Embedder(input_dims=2, num_freqs=int(args.freqs), include_input=True)
    model_cls = getattr(models, str(args.model))
    model = model_cls(embedder.output_size, int(args.emb_size)).to(device)

    ckpt = torch.load(args.load, map_location=device)
    state_dict = ckpt["model_state_dict"]
    model.load_state_dict(state_dict)
    model.eval()

    return model, embedder, workspace, device, map_path


def normalize_yx(yx: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
    h, w = shape
    denom = np.array([h, w], dtype=np.float32)
    return (yx.astype(np.float32) / denom).clip(0.0, 1.0 - 1e-4)


def denormalize_yx(yx_norm: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
    h, w = shape
    y = int(np.clip(yx_norm[0] * h, 0, h - 1))
    x = int(np.clip(yx_norm[1] * w, 0, w - 1))
    return np.array([y, x], dtype=np.int64)


def euclidean_cells(a_rc: Tuple[int, int], b_rc: Tuple[int, int]) -> float:
    dy = float(a_rc[0] - b_rc[0])
    dx = float(a_rc[1] - b_rc[1])
    return float(np.sqrt(dy * dy + dx * dx))


def sample_free_points(workspace: np.ndarray, n: int) -> np.ndarray:
    ys, xs = np.where(workspace == False)
    idx = np.random.choice(len(ys), size=n, replace=len(ys) < n)
    return np.stack([ys[idx], xs[idx]], axis=1)


def pair_metric_distance(
    model,
    embedder,
    points_a_norm: np.ndarray,
    points_b_norm: np.ndarray,
    device: str,
) -> np.ndarray:
    a = torch.from_numpy(points_a_norm).float().to(device)
    b = torch.from_numpy(points_b_norm).float().to(device)
    with torch.no_grad():
        inp = torch.cat([a, b], dim=0)
        pred = model(embedder(inp))
        pred_a = pred[: len(a)]
        pred_b = pred[len(a) :]
        d = (pred_a - pred_b).pow(2).sum(dim=1).sqrt().detach().cpu().numpy()
    return d


def generate_metric_field_to_goal(
    model,
    embedder,
    goal_norm: np.ndarray,
    device: str,
    res: int,
) -> np.ndarray:
    y_coords = np.linspace(0, 1 - 1e-4, res, dtype=np.float32)
    x_coords = np.linspace(0, 1 - 1e-4, res, dtype=np.float32)
    yy, xx = np.meshgrid(y_coords, x_coords, indexing="ij")
    grid = np.stack([yy.reshape(-1), xx.reshape(-1)], axis=1)

    goals = np.repeat(goal_norm[None, :], repeats=len(grid), axis=0)
    d = pair_metric_distance(model, embedder, grid, goals, device)
    return d.reshape(res, res)


def coarse_occupancy(workspace: np.ndarray, res: int) -> np.ndarray:
    h, w = workspace.shape
    y_coords = np.linspace(0, h - 1, res).astype(np.int64)
    x_coords = np.linspace(0, w - 1, res).astype(np.int64)
    return workspace[np.ix_(y_coords, x_coords)]


def nearest_free_cell(occ: np.ndarray, start_yx: Tuple[int, int], radius: int = 6) -> Optional[Tuple[int, int]]:
    sy, sx = start_yx
    h, w = occ.shape
    if 0 <= sy < h and 0 <= sx < w and not occ[sy, sx]:
        return (sy, sx)

    for r in range(1, radius + 1):
        y0, y1 = max(0, sy - r), min(h - 1, sy + r)
        x0, x1 = max(0, sx - r), min(w - 1, sx + r)
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                if not occ[y, x]:
                    return (y, x)
    return None


def gradient_descent_plan(
    field: np.ndarray,
    occ: np.ndarray,
    start_rc: Tuple[int, int],
    goal_rc: Tuple[int, int],
    max_steps: int,
) -> Tuple[bool, int, float, float]:
    current = start_rc
    visited = {current: 1}
    min_dist = euclidean_cells(current, goal_rc)

    neigh = [
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1),           (0, 1),
        (1, -1),  (1, 0),  (1, 1),
    ]

    for step in range(max_steps):
        if max(abs(current[0] - goal_rc[0]), abs(current[1] - goal_rc[1])) <= 1:
            final_dist = euclidean_cells(current, goal_rc)
            min_dist = min(min_dist, final_dist)
            return True, step, min_dist, final_dist

        best = current
        best_val = field[current]

        for dy, dx in neigh:
            ny, nx = current[0] + dy, current[1] + dx
            if ny < 0 or ny >= field.shape[0] or nx < 0 or nx >= field.shape[1]:
                continue
            if occ[ny, nx]:
                continue
            val = field[ny, nx]
            if val < best_val:
                best_val = val
                best = (ny, nx)

        if best == current:
            final_dist = euclidean_cells(current, goal_rc)
            min_dist = min(min_dist, final_dist)
            return False, step, min_dist, final_dist

        current = best
        cur_dist = euclidean_cells(current, goal_rc)
        min_dist = min(min_dist, cur_dist)
        visited[current] = visited.get(current, 0) + 1
        if visited[current] > 4:
            final_dist = euclidean_cells(current, goal_rc)
            return False, step, min_dist, final_dist

    final_dist = euclidean_cells(current, goal_rc)
    min_dist = min(min_dist, final_dist)
    return False, max_steps, min_dist, final_dist


def obstacle_mask_for_positions(positions_norm: np.ndarray, workspace: np.ndarray) -> np.ndarray:
    h, w = workspace.shape
    ys = np.clip((positions_norm[:, 0] * h).astype(np.int64), 0, h - 1)
    xs = np.clip((positions_norm[:, 1] * w).astype(np.int64), 0, w - 1)
    return workspace[ys, xs]


def cem_best_action(
    model,
    embedder,
    workspace: np.ndarray,
    start_norm: np.ndarray,
    goal_norm: np.ndarray,
    device: str,
    horizon: int,
    iters: int,
    population: int,
    elite_frac: float,
    action_std: float,
    action_clip: float,
) -> np.ndarray:
    elite_n = max(2, int(population * elite_frac))

    mean = np.zeros((horizon, 2), dtype=np.float32)
    std = np.ones((horizon, 2), dtype=np.float32) * action_std

    for _ in range(iters):
        samples = np.random.randn(population, horizon, 2).astype(np.float32) * std[None] + mean[None]
        samples = np.clip(samples, -action_clip, action_clip)

        pos = np.repeat(start_norm[None, :], population, axis=0)
        total_collision = np.zeros((population,), dtype=np.float32)
        total_ctrl = np.zeros((population,), dtype=np.float32)

        for t in range(horizon):
            pos = np.clip(pos + samples[:, t, :], 0.0, 1.0 - 1e-4)
            total_collision += obstacle_mask_for_positions(pos, workspace).astype(np.float32)
            total_ctrl += np.linalg.norm(samples[:, t, :], axis=1)

        goals = np.repeat(goal_norm[None, :], population, axis=0)
        terminal_d = pair_metric_distance(model, embedder, pos, goals, device)

        cost = terminal_d + 35.0 * total_collision + 0.2 * total_ctrl
        elite_idx = np.argsort(cost)[:elite_n]
        elite = samples[elite_idx]

        mean = elite.mean(axis=0)
        std = elite.std(axis=0) + 1e-4

    return mean[0]


def maybe_project_to_free(pos_norm: np.ndarray, workspace: np.ndarray) -> np.ndarray:
    if not obstacle_mask_for_positions(pos_norm[None, :], workspace)[0]:
        return pos_norm

    h, w = workspace.shape
    center = denormalize_yx(pos_norm, (h, w))
    cy, cx = int(center[0]), int(center[1])

    best = None
    best_cost = float("inf")
    for r in range(1, 7):
        y0, y1 = max(0, cy - r), min(h - 1, cy + r)
        x0, x1 = max(0, cx - r), min(w - 1, cx + r)
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                if workspace[y, x]:
                    continue
                cand = np.array([(y + 0.5) / h, (x + 0.5) / w], dtype=np.float32)
                c = float(np.linalg.norm(cand - pos_norm))
                if c < best_cost:
                    best_cost = c
                    best = cand

    return best if best is not None else pos_norm


def cem_plan_to_goal(
    model,
    embedder,
    workspace: np.ndarray,
    start_norm: np.ndarray,
    goal_norm: np.ndarray,
    device: str,
    exec_steps: int,
    success_radius_norm: float,
    horizon: int,
    iters: int,
    population: int,
    elite_frac: float,
    action_std: float,
    action_clip: float,
) -> Tuple[bool, int, float, float]:
    pos = start_norm.copy().astype(np.float32)
    min_dist = float(np.linalg.norm(pos - goal_norm))

    for step in range(exec_steps):
        cur_dist = float(np.linalg.norm(pos - goal_norm))
        min_dist = min(min_dist, cur_dist)
        if cur_dist <= success_radius_norm:
            return True, step, min_dist, cur_dist

        action = cem_best_action(
            model=model,
            embedder=embedder,
            workspace=workspace,
            start_norm=pos,
            goal_norm=goal_norm,
            device=device,
            horizon=horizon,
            iters=iters,
            population=population,
            elite_frac=elite_frac,
            action_std=action_std,
            action_clip=action_clip,
        )

        pos = np.clip(pos + action, 0.0, 1.0 - 1e-4)
        pos = maybe_project_to_free(pos, workspace)
        cur_dist = float(np.linalg.norm(pos - goal_norm))
        min_dist = min(min_dist, cur_dist)

    final_dist = float(np.linalg.norm(pos - goal_norm))
    min_dist = min(min_dist, final_dist)
    return False, exec_steps, min_dist, final_dist


def evaluate(args: argparse.Namespace) -> None:
    set_seed(args.seed)

    model, embedder, workspace, device, map_path = load_model_and_map(args)
    h, w = workspace.shape

    free_points = sample_free_points(workspace, args.num_goals + 1)
    start_rc = free_points[0]
    goal_rcs = free_points[1:]

    start_norm = normalize_yx(start_rc.astype(np.float32), (h, w))

    coarse_occ = coarse_occupancy(workspace, args.field_res)

    gd_success = 0
    cem_success = 0
    gd_steps_all: List[int] = []
    cem_steps_all: List[int] = []
    gd_min_cells_all: List[float] = []
    gd_final_cells_all: List[float] = []
    cem_min_cells_all: List[float] = []
    cem_final_cells_all: List[float] = []
    straight_cells_all: List[float] = []

    success_radius_norm = float(args.success_radius_cells) / float(min(h, w))

    print("=== Speed Field Usability Evaluation ===")
    print(f"checkpoint: {args.load}")
    print(f"map: {map_path}")
    print(f"device: {device}")
    print(f"start (row,col): ({int(start_rc[0])}, {int(start_rc[1])})")
    print(f"goals: {len(goal_rcs)}")

    for i, goal_rc in enumerate(goal_rcs, start=1):
        goal_norm = normalize_yx(goal_rc.astype(np.float32), (h, w))
        straight_cells = euclidean_cells((int(start_rc[0]), int(start_rc[1])), (int(goal_rc[0]), int(goal_rc[1])))

        # Build a model-derived scalar field: predicted metric distance to this goal.
        field = generate_metric_field_to_goal(
            model=model,
            embedder=embedder,
            goal_norm=goal_norm,
            device=device,
            res=args.field_res,
        )

        s_res = denormalize_yx(start_norm, (args.field_res, args.field_res))
        g_res = denormalize_yx(goal_norm, (args.field_res, args.field_res))

        s_fix = nearest_free_cell(coarse_occ, (int(s_res[0]), int(s_res[1])))
        g_fix = nearest_free_cell(coarse_occ, (int(g_res[0]), int(g_res[1])))

        if s_fix is None or g_fix is None:
            gd_ok, gd_steps, gd_min_cells_res, gd_final_cells_res = False, 0, float("inf"), float("inf")
        else:
            gd_ok, gd_steps, gd_min_cells_res, gd_final_cells_res = gradient_descent_plan(
                field=field,
                occ=coarse_occ,
                start_rc=s_fix,
                goal_rc=g_fix,
                max_steps=args.gd_max_steps,
            )

        # Convert coarse-grid distance units back to map-cell units.
        coarse_to_map = float(min(h, w)) / float(args.field_res)
        gd_min_cells = gd_min_cells_res * coarse_to_map
        gd_final_cells = gd_final_cells_res * coarse_to_map

        cem_ok, cem_steps, cem_min_norm, cem_final_norm = cem_plan_to_goal(
            model=model,
            embedder=embedder,
            workspace=workspace,
            start_norm=start_norm,
            goal_norm=goal_norm,
            device=device,
            exec_steps=args.cem_exec_steps,
            success_radius_norm=success_radius_norm,
            horizon=args.cem_horizon,
            iters=args.cem_iters,
            population=args.cem_population,
            elite_frac=args.cem_elite_frac,
            action_std=args.cem_action_std,
            action_clip=args.cem_action_clip,
        )

        cem_min_cells = cem_min_norm * float(min(h, w))
        cem_final_cells = cem_final_norm * float(min(h, w))

        gd_success += int(gd_ok)
        cem_success += int(cem_ok)
        gd_steps_all.append(int(gd_steps))
        cem_steps_all.append(int(cem_steps))
        gd_min_cells_all.append(float(gd_min_cells))
        gd_final_cells_all.append(float(gd_final_cells))
        cem_min_cells_all.append(float(cem_min_cells))
        cem_final_cells_all.append(float(cem_final_cells))
        straight_cells_all.append(float(straight_cells))

        print(
            f"goal {i:03d}/{len(goal_rcs)} | "
            f"L2 start->goal {straight_cells:.2f}c | "
            f"GD: {'OK' if gd_ok else 'FAIL'} ({gd_steps} steps, "
            f"closest {gd_min_cells:.2f}c, final {gd_final_cells:.2f}c) | "
            f"CEM: {'OK' if cem_ok else 'FAIL'} ({cem_steps} steps, "
            f"closest {cem_min_cells:.2f}c, final {cem_final_cells:.2f}c)"
        )

    n = len(goal_rcs)
    gd_rate = 100.0 * gd_success / max(1, n)
    cem_rate = 100.0 * cem_success / max(1, n)

    print("\n=== Summary ===")
    print(f"Gradient descent success: {gd_success}/{n} ({gd_rate:.1f}%)")
    print(f"CEM success:            {cem_success}/{n} ({cem_rate:.1f}%)")
    print(
        "Straight-line start->goal (cells): "
        f"mean {np.mean(straight_cells_all):.2f}, "
        f"median {np.median(straight_cells_all):.2f}, "
        f"min {np.min(straight_cells_all):.2f}, "
        f"max {np.max(straight_cells_all):.2f}"
    )
    print(f"GD mean steps:  {np.mean(gd_steps_all):.1f}")
    print(f"CEM mean steps: {np.mean(cem_steps_all):.1f}")
    print(
        "GD closest distance (cells): "
        f"mean {np.mean(gd_min_cells_all):.2f}, "
        f"median {np.median(gd_min_cells_all):.2f}, "
        f"best {np.min(gd_min_cells_all):.2f}"
    )
    print(
        "GD final distance (cells):   "
        f"mean {np.mean(gd_final_cells_all):.2f}, "
        f"median {np.median(gd_final_cells_all):.2f}, "
        f"best {np.min(gd_final_cells_all):.2f}"
    )
    print(
        "CEM closest distance (cells): "
        f"mean {np.mean(cem_min_cells_all):.2f}, "
        f"median {np.median(cem_min_cells_all):.2f}, "
        f"best {np.min(cem_min_cells_all):.2f}"
    )
    print(
        "CEM final distance (cells):   "
        f"mean {np.mean(cem_final_cells_all):.2f}, "
        f"median {np.median(cem_final_cells_all):.2f}, "
        f"best {np.min(cem_final_cells_all):.2f}"
    )


if __name__ == "__main__":
    evaluate(parse_args())
