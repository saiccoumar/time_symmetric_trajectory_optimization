# Import this FIRST in the entire program before matplotlib
import open3d as o3d

import time
from typing import Union

import matplotlib
from matplotlib import pyplot as plt
import numpy as np
import torch

import signal
signal.signal(signal.SIGINT, signal.SIG_DFL)

def cartesian_distance(a, b):
    '''
    Takes two BxN arrays
    and returns the distance between each row
    Returns Bx1
    '''
    assert a.shape == b.shape
    assert len(a.shape) == 2
    
    eps = torch.tensor(1e-6)

    return (a - b).pow(2).sum(1).maximum(eps).sqrt().unsqueeze(1)

def collate_5_tuple(t): 
    a, b, c, d, e = zip(*t)
    return torch.cat(a, dim=0), torch.cat(b, dim=0), torch.cat(c, dim=0), torch.cat(d, dim=0), torch.cat(e, dim=0)


last_fire_times = {}
def is_it_time_yet(name, period: Union[int, str]):
    '''
    Poll this function, and it will return true periodically.
    
    The `period` argument specifies the kind of period:
      - integer N or string "N": return true every N polls 
      - string formatted as "Nsec": return true every N seconds (can be fractional)
      
    `name` differentiates periods so they can be internally tracked
    '''
    are_we_counting_seconds = 'sec' in period if type(period) == str else False
    duration_as_float = float(period.replace('sec', '')) if are_we_counting_seconds else float(period)
            
    if are_we_counting_seconds:
        # seconds
        if name not in last_fire_times:
            last_fire_times[name] = time.time()
                
        if time.time() - last_fire_times[name] > duration_as_float:
            last_fire_times[name] = time.time()
            return True
        else:
            return False
    else:
        # iters
        if name not in last_fire_times:
            last_fire_times[name] = 0
                
        last_fire_times[name] += 1
        
        if last_fire_times[name] >= duration_as_float:
            last_fire_times[name] = 0
            return True
        else:
            return False
        
######## Vis utils #########

vis3d_init = False  
vis, pcd = None, None

def vis3d(model, embedding, device='cuda'):
    
    global vis3d_init, vis, pcd
    if not vis3d_init:
        vis = o3d.visualization.Visualizer()
        vis.create_window(height=480, width=640)
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(np.array([[1, 1, 1], [-1, -1, -1]], dtype=float))
        pcd.colors = o3d.utility.Vector3dVector(np.zeros((2, 3), dtype=float))
        vis.add_geometry(pcd)
        view_ctl = vis.get_view_control()
        view_ctl.set_lookat((0, 0, 0))
        
        vis3d_init = True
    
    start_point = torch.rand(1, 2)
    
    step = 50
    y_coords = torch.linspace(0, 1 - 1e-4, step)
    x_coords = torch.linspace(0, 1 - 1e-4, step)
    Y, X = torch.meshgrid(y_coords, x_coords, indexing='ij')
    xx = X.flatten()
    yy = Y.flatten()
    
    input_coords = torch.stack((yy, xx)).T
    input_coords = torch.concat((start_point, input_coords))
    
    colors = torch.hstack((input_coords, torch.zeros(len(input_coords), 1)))
        
    output_projections = model(embedding(input_coords.to(device)))
    output_projections = output_projections.detach().cpu()
        
    # Convert 2D -> 3D
    if output_projections.shape[1] == 2:
        output_projections = torch.hstack((output_projections, torch.zeros(len(output_projections), 1)))
        
    assert output_projections.shape[1] == 3
        
    pcd.points = o3d.utility.Vector3dVector(output_projections)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    
    vis.update_geometry(pcd)    

def vis2d(model, embedding, device='cuda'):
    '''
    Print a level-set map of travel time from a random freespace point
    '''
    plt.cla()
        
    step = 100
    y_coords = torch.linspace(0, 1 - 1e-4, step)
    x_coords = torch.linspace(0, 1 - 1e-4, step)
    Y, X = torch.meshgrid(y_coords, x_coords, indexing='ij')
    xx = X.flatten()
    yy = Y.flatten()
    
    start_point = torch.rand(1, 2)
    
    input_coords = torch.stack((yy, xx)).T
    input_coords = torch.concat((start_point, input_coords)).to(device)
        
    output_projections = model(embedding(input_coords))
    output_projections = output_projections.detach().cpu()
    pred_dists = cartesian_distance(output_projections[1:], output_projections[0].repeat(len(output_projections)-1, 1))
    
    pred_dists[pred_dists > 6] = 6
    
    field = pred_dists.view(Y.shape)
    
    field[(start_point[0, 0] * step).long(), 
          (start_point[0, 1] * step).long()] = -5
        
    plt.imshow(field)
    
    # levels = np.logspace(np.log10(1), np.log10(2 + 1), num=10) - 1
    levels = np.linspace(0, 3, num=30)
    # plt.contour(field, levels=levels, norm=matplotlib.colors.Normalize())
    
    plt.title('Speed fields')
    plt.pause(0.001)

def gui_event_loop():
    '''
    Poll event loop for GUIs. This allows the matplotlib/os3 windows to resize, respond to hover, etc 
    without waiting for the next data refresh 
    '''
    
    plt.pause(0.0001)
    
    global vis3d_init
    if vis3d_init: 
        vis.poll_events()
        vis.update_renderer()
    