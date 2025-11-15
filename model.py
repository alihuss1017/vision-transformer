import torch
import torch.nn as nn
from config import cfg

class Patching(nn.Module):
    def __init__(self, img_size: int, patch_size: int):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.unfold = nn.Unfold(kernel_size = patch_size, stride = patch_size)
    
    def forward(self, x): # x -> (batch_size, img_size, img_size, num_channels)    
        x = x.permute(0, 3, 1, 2) # -> (batch_size, num_channels, img_size, img_width)
        x = self.unfold(x) # -> (batch_size, num_channels * patch_size ** 2, num_patches)
        x = x.transpose(1, 2) # -> (batch_size, num_patches, num_channels * patch_size ** 2)

        return x
    

class LinearProjection(nn.Module):
    def __init__(self, D: int, patch_size: int):
        super().__init__()
        self.D = D
        self.linear_proj = nn.Linear(3 * patch_size ** 2, D)
    
    def forward(self, x): # x -> (batch_size, num_patches, num_channels * patch_size ** 2)
        return self.linear_proj(x) # -> (batch_size, num_patches, D)


class Embedding(nn.Module):
    def __init__(self, D: int, img_size: int, patch_size: int):
        super().__init__()
        self.D = D
        self.img_size = img_size
        self.patch_size = patch_size

        num_patches = (img_size ** 2) // (patch_size ** 2)
        # class token initialized as (1, 1, D), then expanded to (64, 1, D) for all batches to share the same learnable/memory.
        self.cls_token = nn.Parameter(torch.randn(1, 1, D)) # (1, 1, D)
        self.pe = nn.Parameter(torch.randn(1, num_patches + 1, D)) # (1, num_patches + 1, D)

        self.dropout = nn.Dropout(0.1)

    def forward(self, x): # x -> (batch_size, num_patches, D)
        cls_token = self.cls_token.expand(x.shape[0], -1, -1)

        x = torch.concat([cls_token, x], dim = 1) # -> (batch_size, num_patches + 1, D)
        return self.dropout(x + self.pe) # -> (batch_size, num_patches + 1, D)


class LayerNorm(nn.Module):
    def __init__(self, D: int, eps: int = 1e-6):
        super().__init__()
        self.eps = eps
        self.alpha = nn.Parameter(torch.ones((D)))
        self.beta = nn.Parameter(torch.zeros(D))
    
    def forward(self, x): # x -> (batch_size, num_patches + 1, D)
        means = x.mean(dim = -1, keepdim = True) # -> (batch_size, num_patches + 1, 1)
        vars = x.var(dim = -1, keepdim = True) # -> (batch_size, num_patches + 1, 1)

        x_hat = (x - means) / (torch.sqrt(vars + self.eps)) # -> (batch_size, num_patches + 1, D)

        y = self.alpha * x_hat + self.beta # -> (batch_size, num_patches + 1, D)

        return y 

class MHA(nn.Module):
    def __init__(self, D: int, num_heads: int):
        super().__init__()
        self.W_q = nn.Linear(D, D)
        self.W_k = nn.Linear(D, D)
        self.W_v = nn.Linear(D, D)
        self.W_o = nn.Linear(D, D)
        self.num_heads = num_heads
        self.d_k = D // num_heads

        self.dropout = nn.Dropout(0.1)
    
    def forward(self, q, k, v): # q, k, v -> (batch_size, num_patches + 1, D)

        # -> (batch_size, num_patches, D)
        q = self.W_q(q) 
        k = self.W_k(k)
        v = self.W_v(v)

        # -> (batch_size, num_heads, num_patches, d_k)
        q = q.view(*q.shape[0:2], self.num_heads, -1).transpose(1, 2)
        k = k.view(*k.shape[0:2], self.num_heads, -1).transpose(1, 2)
        v = v.view(*v.shape[0:2], self.num_heads, -1).transpose(1, 2)

        attn_scores = q @ k.transpose(-2, -1) / torch.sqrt(torch.tensor(self.d_k)) # -> (batch_size, num_heads, num_patches, num_patches)
        out = torch.softmax(attn_scores, dim = -1) @ v # -> (batch_size, num_heads, num_patches, d_k)

        out = out.transpose(1, 2).contiguous().view(out.shape[0], out.shape[2], -1) # -> (batch_size, num_patches, D)

        return self.dropout(self.W_o(out)) # -> (batch_size, num_patches, D)

class MLP(nn.Module):
    def __init__(self, D: int):
        super().__init__()
        self.l1 = nn.Linear(D, 4 * D)
        self.gelu = nn.GELU()
        self.l2 = nn.Linear(4 * D, D)
        self.dropout = nn.Dropout(0.1)
    
    def forward(self, x):  # x -> (batch_size, num_patches + 1, D)
        return self.dropout(self.l2(self.gelu(self.l1(x)))) # -> (batch_size, num_patches + 1, D)

class ResidualConnection(nn.Module):
    def __init__(self, layer_norm, sub_layer: (MHA | MLP)):
        super().__init__()
        self.layer_norm = layer_norm
        self.sub_layer = sub_layer
    
    def forward(self, x):
        x = self.layer_norm(x)
        if isinstance(self.sub_layer, MHA):
            return x + self.sub_layer(x, x, x)
        
        else:
            return x + self.sub_layer(x)


class EncoderBlock(nn.Module):
    def __init__(self, D: int, num_heads: int):
        super().__init__()
        self.D = int
        self.rc1 = ResidualConnection(LayerNorm(D), MHA(D, num_heads)) # x + (x -> norm -> MHA)
        self.rc2 = ResidualConnection(LayerNorm(D), MLP(D)) # x + (x -> norm -> MLP)

    def forward(self, x): # x -> (batch_size, num_patches + 1, D)
        return self.rc2(self.rc1(x)) # -> (batch_size, num_patches + 1, D)
    
class Encoder(nn.Module):
    def __init__(self, layers: nn.ModuleList):
        super().__init__()
        self.layers = layers
    
    def forward(self, x): # x -> (batch_size, num_patches + 1, D)
        for layer in self.layers: 
            x = layer(x) # -> (batch_size, num_patches + 1, D)
        
        return x
    
class ProjectionHead(nn.Module):
    def __init__(self, D: int, num_classes: int):
        super().__init__()
        self.linear = nn.Linear(D, num_classes)

    def forward(self, x): # x -> (batch_size, D)
        return self.linear(x) # x -> (batch_size, num_classes)

class VisionTransformer(nn.Module):
    def __init__(self, patcher: Patching, 
                 patch_projection: LinearProjection, embedder: Embedding, encoder: Encoder,
                 proj_head: ProjectionHead):
        super().__init__()

        self.patcher = patcher
        self.patch_projection = patch_projection
        self.embedder = embedder
        self.encoder = encoder
        self.proj_head = proj_head
    
    def encode(self, x): # x -> (batch_size, img_size, img_size, num_channels)
        patches = self.patcher(x) # -> (batch_size, num_patches, num_channels * patch_size ** 2)
        proj_patches = self.patch_projection(patches) # -> (batch_size, num_patches, D)
        embeddings = self.embedder(proj_patches) # -> (batch_size, num_patches + 1, D)
        encoded_outputs = self.encoder(embeddings) # -> (batch_size, num_patches + 1, D)

        return encoded_outputs[:, 0] # return <CLS> embeddings only for MLP Head

    def project(self, x):
        return self.proj_head(x)


def build_vision_transformer(D: int, img_size: int, patch_size: int, num_heads: int, 
                             num_blocks: int, num_classes: int):
    
    patcher = Patching(img_size, patch_size)
    patch_projection = LinearProjection(D, patch_size)
    embedder = Embedding(D, img_size, patch_size)
    encoder = Encoder(nn.ModuleList([EncoderBlock(D, num_heads) for _ in range(num_blocks)]))
    proj_head = ProjectionHead(D, num_classes)

    vit = VisionTransformer(patcher, patch_projection, embedder, encoder, proj_head)

    return vit

