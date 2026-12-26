import torch
# from torch import nn
import torch.nn as nn

###VQ-VAE###
class VectorQuantizer(nn.Module):
    """
    VQ Layer that maps the continuous encoder output to its closest 
    embedding vector in the codebook.
    """
    def __init__(self, num_embeddings, embedding_dim, commitment_cost=0.25):
        super(VectorQuantizer, self).__init__()
        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings
        self.commitment_cost = commitment_cost
        
        # Initialize codebook embeddings
        self.embedding = nn.Embedding(self.num_embeddings, self.embedding_dim)
        self.embedding.weight.data.uniform_(-1 / self.num_embeddings, 1 / self.num_embeddings)

    def forward(self, inputs):
        # inputs shape: [batch_size, embedding_dim] (e.g., [B, 8])
        
        # Calculate distances between inputs and codebook vectors: (B, K)
        # ||x - e||^2 = ||x||^2 + ||e||^2 - 2 * x * e
        distances = (torch.sum(inputs**2, dim=1, keepdim=True) 
                     + torch.sum(self.embedding.weight**2, dim=1)
                     - 2 * torch.matmul(inputs, self.embedding.weight.t()))
                     
        # Find closest codebook index for each element in batch
        encoding_indices = torch.argmin(distances, dim=1).unsqueeze(1)
        
        # Quantize inputs to closest embedding
        quantized = self.embedding(encoding_indices).squeeze(1)
        
        # VQ Loss formulation
        # 1. Dictionary loss (moves codebook closer to encoder outputs)
        # 2. Commitment loss (prevents encoder outputs from fluctuating too much)
        """
        To do : Calculate the dictionary an commitment losses
        """

        loss_dictionary = nn.functional.mse_loss(quantized, inputs.detach())    # ||sg[z_e] - z_q||^2 : moves codebook
        loss_commitment = nn.functional.mse_loss(inputs, quantized.detach())   # ||z_e - sg[z_q]||^2 : commits encoder
        

        vq_loss = loss_dictionary + self.commitment_cost * loss_commitment
        
        # Straight-Through Estimator (STE) trick to bypass non-differentiable argmin
        quantized = inputs + (quantized - inputs).detach()
        
        return quantized, vq_loss, encoding_indices


class AENet(nn.Module):
    def __init__(self, input_dim, block_size, num_embeddings=128, embedding_dim=16):
        super(AENet, self).__init__()
        self.input_dim = input_dim
        
        self.cov_source = nn.Parameter(torch.zeros(block_size, block_size), requires_grad=False)
        self.cov_target = nn.Parameter(torch.zeros(block_size, block_size), requires_grad=False)
        
        self.encoder = nn.Sequential(
            nn.Linear(self.input_dim, 128),
            nn.BatchNorm1d(128, momentum=0.01, eps=1e-03),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.BatchNorm1d(128, momentum=0.01, eps=1e-03),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.BatchNorm1d(128, momentum=0.01, eps=1e-03),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.BatchNorm1d(128, momentum=0.01, eps=1e-03),
            nn.ReLU(),
            nn.Linear(128, embedding_dim),
            nn.BatchNorm1d(embedding_dim, momentum=0.01, eps=1e-03),
            nn.ReLU(),
        )
        
        # Vector Quantizer Layer
        self.vq_layer = VectorQuantizer(num_embeddings, embedding_dim, commitment_cost=0.25)
        
        # Decoder: Maps the discrete quantized embedding back to input space
        self.decoder = nn.Sequential(
            nn.Linear(embedding_dim, 128),
            nn.BatchNorm1d(128, momentum=0.01, eps=1e-03),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.BatchNorm1d(128, momentum=0.01, eps=1e-03),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.BatchNorm1d(128, momentum=0.01, eps=1e-03),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.BatchNorm1d(128, momentum=0.01, eps=1e-03),
            nn.ReLU(),
            nn.Linear(128, self.input_dim)
        )

    def forward(self, x):
        # Encode into continuous representation
        z_continuous = self.encoder(x.view(-1, self.input_dim))
        
        # Quantize continuous vectors into discrete codebook elements
        z_quantized, vq_loss, encoding_indices = self.vq_layer(z_continuous)
        
        # Reconstruct data from quantized bottleneck
        x_recon = self.decoder(z_quantized)
        
        # Returns reconstructed data, codebook loss, and token indices for analysis/sampling
        return x_recon, vq_loss, encoding_indices




# class AENet(nn.Module):
#     def __init__(self,input_dim, block_size):
#         super(AENet,self).__init__()
#         self.input_dim = input_dim
#         self.cov_source = nn.Parameter(torch.zeros(block_size, block_size), requires_grad=False)
#         self.cov_target = nn.Parameter(torch.zeros(block_size, block_size), requires_grad=False)

#         self.encoder = nn.Sequential(
#             nn.Linear(self.input_dim,128),
#             nn.BatchNorm1d(128,momentum=0.01, eps=1e-03),
#             nn.ReLU(),
#             nn.Linear(128,128),
#             nn.BatchNorm1d(128,momentum=0.01, eps=1e-03),
#             nn.ReLU(),
#             nn.Linear(128,128),
#             nn.BatchNorm1d(128,momentum=0.01, eps=1e-03),
#             nn.ReLU(),
#             nn.Linear(128,128),
#             nn.BatchNorm1d(128,momentum=0.01, eps=1e-03),
#             nn.ReLU(),
#             nn.Linear(128,8),
#             nn.BatchNorm1d(8,momentum=0.01, eps=1e-03),
#             nn.ReLU(),
#         )

#         self.decoder = nn.Sequential(
#             nn.Linear(8,128),
#             nn.BatchNorm1d(128,momentum=0.01, eps=1e-03),
#             nn.ReLU(),
#             nn.Linear(128,128),
#             nn.BatchNorm1d(128,momentum=0.01, eps=1e-03),
#             nn.ReLU(),
#             nn.Linear(128,128),
#             nn.BatchNorm1d(128,momentum=0.01, eps=1e-03),
#             nn.ReLU(),
#             nn.Linear(128,128),
#             nn.BatchNorm1d(128,momentum=0.01, eps=1e-03),
#             nn.ReLU(),
#             nn.Linear(128,self.input_dim)
#         )

#     def forward(self, x):
#         z = self.encoder(x.view(-1,self.input_dim))
#         return self.decoder(z), z

