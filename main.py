
# Imports open3d, which must be done before other graphics libs
import utils

import argparse
import datetime
import json
import os
from itertools import cycle

from matplotlib import pyplot as plt

import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

import models
from models import Embedder, FullSize, MiniSize, SmallSize
from utils import cartesian_distance, collate_5_tuple, is_it_time_yet, vis2d, vis3d, gui_event_loop
from datasets import PathsDataset, load_binary_image

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train a model to learn shortest paths')
    
    # Key parameters
    parser.add_argument('--map', type=str, default='maps/maze.png', help='input maze')
    parser.add_argument('--epochs', type=int, default=10000, help='Number of epochs to train.')
    parser.add_argument('--load', type=str, default=None, help='load checkpoints from .pth')
    parser.add_argument('--lr', type=float, default=1e-3, help='learning rate')
    parser.add_argument('--batch', type=int, default=128, help='batch size')
    parser.add_argument('--emb_size', type=int, default=20, help='embedding size')
    parser.add_argument('--weight_decay', type=float, default=5, help='weight decay')
        
    # Model settings
    parser.add_argument('--model', type=str, default='FullSize', help='exact class name of model')
    parser.add_argument('--device', type=str, default='cuda', help='device')
    parser.add_argument('--freqs', type=int, default=7, help='Number of fourier frequencies (Each additional frequency partitions the domain [0, 1] in half)')
    
    # Visualization
    parser.add_argument('--vis', default='20sec', type=str, help='show map periodically according to is_it_time_yet() '
                                                              'Set to \'never\' to never show')
    parser.add_argument('--infer', action='store_true', help='View outputs of model loaded with --load. No training')
    parser.add_argument('--headless', action='store_true', help='Save inference frames to disk instead of opening GUI windows')
    parser.add_argument('--infer_steps', type=int, default=200, help='Number of frames to render in headless inference mode')
    parser.add_argument('--infer_outdir', type=str, default='inference_frames', help='Output folder for headless inference frames')
    
    # Checkpointing
    parser.add_argument('--save_folder', type=str, default='checkpoints', help='checkpoints folder')
    parser.add_argument('--save_every', type=str, default='60sec', help='save periodically according to is_it_time_yet()')
    
    args, unknown = parser.parse_known_args()
    
    run_name = datetime.datetime.now().strftime('%b%d_%H.%M.%S')
    
    # Load args from file
    if args.load is not None:        
        def replace_ext(path):
            root, _ = os.path.splitext(path)
            return root + '.args'
        
        # Load args from json
        t_args = argparse.Namespace()
        with open(replace_ext(args.load), 'rt') as fp:
            t_args.__dict__.update(json.load(fp))
            
        print('Model Checkpoint Args\n', ' '.join([f'--{k} {v}' for k,v in t_args.__dict__.items()]))
        
        args = parser.parse_args(namespace=t_args)
    
    # Load Data 
    workspace = load_binary_image(args.map)
    dataset = PathsDataset(workspace)
    dataloader = DataLoader(dataset, batch_size=args.batch, shuffle=True, collate_fn=collate_5_tuple, num_workers=8)
    
    # Create model
    embedder = Embedder(input_dims=2, num_freqs=args.freqs, include_input=True)
    model = getattr(models, args.model)(embedder.output_size, args.emb_size).to(args.device)
    if torch.cuda.device_count() > 1:
        print(f'Using {torch.cuda.device_count()} GPUs')
        model = nn.DataParallel(model)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    mse = nn.MSELoss()
    
    # We observe that the speed along the geodesic is the same as the speed along the straight metric path
    # 1 / S = d/ds T, where s is the straight path from a to b in metric space 
    #                 that corresponds to the geodesic approximation in c-space
    # 1 / S = d/ds sqrt( { { (a + s(b-a)) - a}^2 }.sum(axis=1) )
    # 1 / S = d/ds sqrt( { s(b-a)^2 }.sum(axis=1) )
    # 1 / S = -1/2 * { {s(b-a)^2 }.sum(axis=1) }^{-1/2} * {  2s(b-a) * (b-a)  }.sum(axis=1)
    
    def grad_along_geodesic_at_b(a, b):
        '''
        Given BxD a and BxD b, two batched metric embeddings, find the gradient of |a, b| at b with respect to s, 
        the straight line between a and b. This approximates 1 / S
        '''
        ret = -0.5 * ( (b-a).pow(2).sum(axis=1) )**-0.5 * (  2 * (b-a) * (b-a) ).sum(axis=1)
        return ret
    
    decay_rate = 3e-2
    
    # Loading checkpoints
    step = 0
    if args.load is not None:
        checkpoint = torch.load(args.load, map_location=args.device)
        state_dict = checkpoint['model_state_dict']
        # Handle checkpoint saved with or without DataParallel
        if isinstance(model, nn.DataParallel):
            model.module.load_state_dict(state_dict)
        else:
            model.load_state_dict(state_dict)
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        step = checkpoint['epoch']
        run_name = checkpoint['run_name']
    
    if args.infer:
        model.eval()
        with torch.no_grad():
            if args.headless:
                plt.switch_backend('Agg')
                os.makedirs(args.infer_outdir, exist_ok=True)
                print(f'Headless inference enabled. Saving {args.infer_steps} frames to {args.infer_outdir}')
                infer_losses = []
                data_iter = cycle(dataloader)
                for i in range(args.infer_steps):
                    sources, dests, travel_times, source_speeds, dest_speeds = next(data_iter)
                    del source_speeds, dest_speeds
                    sources = sources.to(args.device)
                    dests = dests.to(args.device)
                    travel_times = travel_times.to(args.device)

                    concat_input = torch.concat((sources, dests))
                    pred = model(embedder(concat_input))
                    pred_sources = pred[:len(sources)]
                    pred_dests = pred[len(sources):]
                    pred_dists = cartesian_distance(pred_sources, pred_dests)
                    infer_loss = mse(pred_dists, travel_times) + pred.mean(axis=0).pow(2).sum().sqrt()
                    infer_losses.append(infer_loss.item())
                    print(f'Infer step {i + 1}/{args.infer_steps}, Loss: {infer_loss.item()}')

                    vis2d(model, embedder)
                    out_path = os.path.join(args.infer_outdir, f'frame_{i:05d}.png')
                    plt.savefig(out_path, dpi=150, bbox_inches='tight')
                    plt.clf()

                if infer_losses:
                    avg_loss = sum(infer_losses) / len(infer_losses)
                    print(f'Inference complete. Average Loss: {avg_loss}')

                frame_files = sorted(
                    os.path.join(args.infer_outdir, fname)
                    for fname in os.listdir(args.infer_outdir)
                    if fname.startswith('frame_') and fname.endswith('.png')
                )
                if frame_files:
                    try:
                        from PIL import Image
                        gif_path = os.path.join(args.infer_outdir, 'inference.gif')
                        first_frame = Image.open(frame_files[0])
                        remaining_frames = [Image.open(frame) for frame in frame_files[1:]]
                        first_frame.save(
                            gif_path,
                            save_all=True,
                            append_images=remaining_frames,
                            duration=100,
                            loop=0
                        )
                        first_frame.close()
                        for frame in remaining_frames:
                            frame.close()
                        print(f'GIF saved to {gif_path}')
                        for frame_path in frame_files:
                            try:
                                os.remove(frame_path)
                            except OSError as e:
                                print(f'Could not delete frame {frame_path}: {e}')
                        print('Deleted intermediate PNG frames.')
                    except ImportError:
                        print('Could not create GIF because Pillow is not installed. Install with: pip install pillow')
            else:
                data_iter = cycle(dataloader)
                while True:
                    sources, dests, travel_times, source_speeds, dest_speeds = next(data_iter)
                    del source_speeds, dest_speeds
                    sources = sources.to(args.device)
                    dests = dests.to(args.device)
                    travel_times = travel_times.to(args.device)

                    concat_input = torch.concat((sources, dests))
                    pred = model(embedder(concat_input))
                    pred_sources = pred[:len(sources)]
                    pred_dests = pred[len(sources):]
                    pred_dists = cartesian_distance(pred_sources, pred_dests)
                    infer_loss = mse(pred_dists, travel_times) + pred.mean(axis=0).pow(2).sum().sqrt()
                    print(f'Infer Loss: {infer_loss.item()}')

                    vis2d(model, embedder)
                    plt.show()
        raise SystemExit(0)
            
    # Monitoring
    writer = SummaryWriter(f'runs/{run_name}')
        
    # Actual training
    for sources, dests, travel_times, source_speeds, dest_speeds in dataloader:  
                             
        # Weight_decay schedule
        dyn_weight_decay = args.weight_decay * torch.exp(-torch.tensor(decay_rate * step))
        for param_group in optimizer.param_groups:
            param_group['weight_decay'] = dyn_weight_decay.item()
        
        optimizer.zero_grad()

        # Inference
        dests = dests.to(args.device)
        sources = sources.to(args.device)
        
        concat_input = torch.concat((sources, dests))
        pred = model(embedder(concat_input))
        
        pred_sources = pred[:len(sources)]
        pred_dests = pred[len(sources):]
        
        # Compute the losses
        pred_dists = cartesian_distance(pred_sources, pred_dests)
                
        # Distance error + distance from center
        loss = mse(pred_dists, travel_times.to(args.device)) + pred.mean(axis=0).pow(2).sum().sqrt()
        # loss = mse(1 / dest_speeds.to(args.device), grad_along_geodesic_at_b(pred_sources, pred_dests)) + \
        #        mse(1 / source_speeds.to(args.device), grad_along_geodesic_at_b(pred_dests, pred_sources)) + \
        #         pred.mean(axis=0).pow(2).sum().sqrt()
        
        loss.backward()
        
        optimizer.step()
        
        # Tensorboard
        # for name, param in model.named_parameters():
        #     if param.requires_grad:
        #         writer.add_histogram(f"{name}_grad", param.grad, index)
        #         writer.add_histogram(f"{name}_param", param, index)
                
        # Print loss at the end of each epoch
        print(f'Step {step}/{args.epochs}, Loss: {loss.item()}, Weight Decay: {dyn_weight_decay}')
        writer.add_scalar('Loss/train', loss.item(), step)
        writer.add_scalar('Weight Decay', dyn_weight_decay, step)
        
        # Visualize
        if args.vis != 'never' and is_it_time_yet('visualize_counter', args.vis):
            vis2d(model, embedder)
            if args.emb_size <= 3: vis3d(model, embedder)
        
        # Save weights periodically or when done
        if step == args.epochs or is_it_time_yet('save_counter', args.save_every):
            save_dict = {
                'epoch': step,
                'model_state_dict': model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'run_name': run_name
            }

            save_file_path = f'{args.save_folder}/model_weights_{run_name}_steps{step}.pth'
            save_args_path = f'{args.save_folder}/model_weights_{run_name}_steps{step}.args'
            
            # Delete old weights
            for filename in os.listdir(args.save_folder):
                file_path = os.path.join(args.save_folder, filename)
                if not os.path.isfile(file_path) or not filename.startswith(f'model_weights_{run_name}'):
                    continue
                try: os.remove(file_path)
                except Exception as e: print(f"Failed to delete {file_path}. Reason: {e}")
            
            # Save new weights
            torch.save(save_dict, save_file_path)
            with open(save_args_path, 'wt') as f:
                json.dump(vars(args), f, indent=4)
            print(f'Model and args saved to {save_file_path}')
        
        if step >= args.epochs:
            break
        
        step += 1
        
        gui_event_loop()
