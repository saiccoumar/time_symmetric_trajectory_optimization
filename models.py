import torch
import torch.nn as nn
import torch.nn.functional as F

'''

LOW PRIORITY
Notes: it seems ReLU converges better than Tanh. Perhaps range exceeds [-1, 1]? But then the scaler layer did nothing

Larger networks converge faster? Why?

Why does fan_out perform better?

Skip may actually harm convergence since it introduces the harmful identity prior that the network must "undo".

weight_decay schedule helps learn large topological geometries first, then focus on higher frequencies later.
But only relevant for complex metric spaces far away from identity.

LR does not seem to have effect (within some magnitude of 10). Needs more investigation.

Batch size seems to proportionally speed up convergence

Batchnorm is harmful because it enforces a normal distribution in the output. But our metric is not normal.

Using Ruqi's eikonal refactorization introduces a harmful prior that the SP distance is correlated
to the input distance. The network must intentionally undo this. It seems fine at first, but later 
the loss does not converge as well. See compare_ruqis_faactorization.png 

PRIORITY

Best adaptive weight_decay schedule?

Convergence may improve significantly after the embedding dimension exceeds genus + 2. Needs investigation. 

It SEEMS that adding more fourier frequencies than needed does not harm convergence
Increasing the number of frequencies makes the output noisier but overall converge slightly better. It seems low frequencies
preserve priors about the cartesian grid (smooth manifold, same convergence and makes intuitive visualizations), 
while high frequencies collapse to the optimal noodle. We saw that lower frequencies sometimes converge to degenerate shapes

Ongoing study on FMM length: shorter paths greatly harm convergence. Because when there are only local constraints,
there are degenerate solutions that satisfy the optimization.


'''

class FullSize(nn.Module):
    def __init__(self, input_size, out_dim):
        super().__init__()
        
        self.input_size = input_size
                
        self.fc_layers = nn.Sequential(
            nn.Linear(self.input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            # nn.Linear(256, self.input_size), 
            # nn.ReLU()
        )
        
        self.fc_layers2 = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, out_dim),
        )
        
        self.apply(self.init_weights)

    @staticmethod
    def init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.ReLU):
            pass
        elif isinstance(m, nn.Sequential):
            pass
        elif isinstance(m, nn.Sigmoid):
            pass
        elif isinstance(m, FullSize):
            pass
        elif isinstance(m, nn.Tanh):
            pass
        else:
            raise Exception(f'{type(m)} not supported')

    def forward(self, x):
        assert x.shape[1] == self.input_size
        
        x2 = self.fc_layers(x)
        
        # Do the skip conneciton
        return self.fc_layers2(x2)

class SmallSize(nn.Module):
    def __init__(self, input_size, out_dim):
        super().__init__()
        
        self.input_size = input_size
                
        self.fc_layers = nn.Sequential(
            nn.Linear(self.input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, out_dim),
        )
        self.apply(self.init_weights)

    @staticmethod
    def init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.ReLU):
            pass
        elif isinstance(m, nn.Sequential):
            pass
        elif isinstance(m, nn.Sigmoid):
            pass
        elif isinstance(m, SmallSize):
            pass
        elif isinstance(m, nn.Tanh):
            pass
        elif isinstance(m, nn.BatchNorm1d):
            pass
        else:
            raise Exception(f'{type(m)} not supported by initweights')

    def forward(self, x):
        assert x.shape[1] == self.input_size
        
        return self.fc_layers(x)
        
        # Do the skip connection
        # return self.fc_layers2(x2 + x)
    
class MiniSize(nn.Module):
    def __init__(self, input_size, out_dim):
        super().__init__()
        
        self.input_size = input_size
                
        # Reduced number of layers and units per layer
        self.fc_layers = nn.Sequential(
            nn.Linear(self.input_size, 128),
            nn.ReLU(),
            nn.Linear(128, out_dim),
        )
        
        self.apply(self.init_weights)

    @staticmethod
    def init_weights(m):
        if isinstance(m, nn.Linear) or hasattr(m, 'weight') or hasattr(m, 'bias'):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.ReLU):
            pass
        elif isinstance(m, nn.Sequential):
            pass
        elif isinstance(m, nn.Sigmoid):
            pass
        elif isinstance(m, nn.Tanh):
            pass
        elif isinstance(m, MiniSize):
            pass
        else:
            raise Exception(f'{type(m)} not supported')

    def forward(self, x):
        assert x.shape[1] == self.input_size
        
        return self.fc_layers(x)

class Embedder:
    def __init__(self, input_dims, include_input=True, num_freqs=10, periodic_fns=(torch.sin, torch.cos)):
        self.input_dims = input_dims
        self.include_input = include_input
        self.num_freqs = num_freqs
        self.periodic_fns = periodic_fns
        
        embed_fns = []
        output_size = 0

        if self.include_input:
            embed_fns.append(lambda x: x)
            output_size += self.input_dims

        # Create log-scaled frequency bands
        freq_bands = 2.**torch.linspace(0.0, self.num_freqs, self.num_freqs + 1)

        for freq in freq_bands:
            for p_fn in self.periodic_fns:
                # The lambda function captures the values of freq and p_fn
                # at the moment of the lambda's creation.
                embed_fns.append(lambda x, p_fn=p_fn, freq=freq: p_fn(x * freq))
                output_size += self.input_dims

        self.embed_fns = embed_fns
        self.output_size = output_size

    def __call__(self, inputs):
        return torch.cat([fn(inputs) for fn in self.embed_fns], dim=-1)


if __name__ == '__main__':
    embedder = Embedder(input_dims=3, max_freq_log2=2, num_freqs=2)
    embedded_inputs = embedder(torch.rand((5, 3)))
    print(embedded_inputs.shape)

    # Create the network instance with the gamma functions
    # net = FullSize()
    
    # net 