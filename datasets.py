from matplotlib import pyplot as plt
import matplotlib
import numpy as np
from PIL import Image
import torch
import skfmm
from torch.utils.data import Dataset, DataLoader

def load_binary_image(path, threshold=128):
    """
    Load a PNG image as a binary black and white image into a numpy array.
    
    Args:
    path (str): Path to the PNG image file.
    threshold (int): Threshold for converting image to binary (default is 128).
    
    Where black is True, and white is False
    
    Returns:
    numpy.ndarray: Boolean Numpy array containing the binary image.
    """
    # Load the image
    image = Image.open(path)
    
    # Convert to grayscale
    gray_image = image.convert('L')
    gray_image = np.array(gray_image)
    
    binary_image = gray_image < threshold
    
    return binary_image


def speed_field(map, max_dist=1, constant=2):
    
    zero_set = np.zeros_like(map, dtype=int)
    zero_set[map] = -1.0
    zero_set[~map] = 1.0
    
    speed = skfmm.distance(zero_set, dx=1e-2) 
    speed = np.clip(speed, 0, max_dist)
    
    # Norm 0-1
    speed = speed / max_dist
    
    # Scale
    speed = speed * constant
    
    # Obstacles
    speed[map] = 0.01
    
    # ttt = speed.copy()
    # plt.imshow(ttt)
    # plt.show()
    
    return speed
    
def distance(map, pointa, speed_field):
    assert map[pointa] == False
    
    zero_set = np.ones_like(map, dtype=int)
    zero_set[pointa] = -1
        
    tt = skfmm.travel_time(zero_set, speed_field, narrow=5, dx=1e-2) # narrow=5
    
    # ttt = tt.copy()
    # ttt[pointa] = -1
    # plt.imshow(ttt)
    # # levels = np.logspace(np.log10(1), np.log10(2 + 1), num=10) - 1
    # levels = np.linspace(0, 3, num=30)
    # plt.contour(ttt, levels=levels, norm=matplotlib.colors.Normalize())
    # plt.show()
    
    return tt


def sample_points(workspace, speed_field):
    """
    Samples a set of destination points and their corresponding travel times from a given workspace.

    Parameters:
        workspace (torch.Tensor): A 2D array representing the workspace from which points are sampled.
                                The workspace should have a boolean or numerical representation where
                                travel is possible.
        batch_size (int): The number of destination points to sample.

    Returns:
        destinations (torch.Tensor): Bx2 The sampled destination points.
        travel_times (numpy.ndarray): Bx1 The travel times from the start point to the destination points.
        start_point_tensor (torch.Tensor): 1x2 A tensor containing the start point.
    """
    
    assert len(workspace.shape) == 2
    
    height, width = workspace.shape
    
    freespace_points = np.where(workspace == False)
    freespace_start_index = np.random.randint(0, len(freespace_points[0])-1)
    start_point = freespace_points[0][freespace_start_index], freespace_points[1][freespace_start_index]
    
    distances = torch.from_numpy(distance(workspace, start_point, speed_field)) 
    
    destinations_0, destinations_1 = torch.where(distances > 0)
    # dest_indices = np.random.choice(len(destinations_0), batch_size)
    # destinations_0 = destinations_0[dest_indices]
    # destinations_1 = destinations_1[dest_indices]
    
    travel_times = distances[destinations_0, destinations_1]
    # Regularize
    # travel_times /= distances.max()
    
    # print(list(zip(destinations_0, destinations_1, travel_times)))
    
    a = torch.tensor([start_point]).repeat(len(travel_times)+1, 1)
    b = torch.stack((destinations_0, destinations_1)).T
    c = travel_times.unsqueeze(1)
    
    b = torch.concat((b, torch.tensor([start_point])))
    c = torch.concat((c, torch.tensor([[0]])))
    # print(b, distances.shape, b.max(axis=0), '\n\n')
    # assert(torch.all(b.max(axis=0).values < torch.tensor((workspace.shape))))
    # print(b.max(axis=0))
    speed_field_torch = torch.from_numpy(speed_field)
    d = 1 - speed_field_torch[a[:, 0], a[:, 1]].float()
    e = 1 - speed_field_torch[b[:, 0], b[:, 1]].float()
    
    # Regularize
    a = a / torch.tensor([height, width])
    b = b / torch.tensor([height, width])
    
    # print('sample', a.shape, b.shape, c.shape)
    # print('\na', a, '\nb', b, '\nc', c)
    
    # Source, Dest, Time, source speed, dest speed
    return a.float(), b.float(), c.float(), d.float(), e.float()
    
class PathsDataset(Dataset):
    def __init__(self, workspace):
        self.workspace = workspace
        self.speed_field = speed_field(workspace)
        
    def __len__(self):
        return 10_000_000
    
    def __getitem__(self, index):
        return sample_points(self.workspace, self.speed_field)