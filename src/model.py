from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.vision_transformer import VisionTransformer

from data import to_obs
from loss import SIGReg


class ActionEmbedder(nn.Module):
    def __init__(self, action_dim=10, emb_dim=192, smoothed_dim=10, mlp_scale=4):
        super().__init__()
        self.patch_embed = nn.Conv1d(action_dim, smoothed_dim, kernel_size=1)
        self.embed = nn.Sequential(
            nn.Linear(smoothed_dim, mlp_scale * emb_dim),
            nn.SiLU(),
            nn.Linear(mlp_scale * emb_dim, emb_dim),
        )

    def forward(self, x):
        x = self.patch_embed(x.float().transpose(1, 2)).transpose(1, 2)
        return self.embed(x)


class CausalAttention(nn.Module):
    def __init__(self, dim=192, heads=16, dim_head=64, dropout=0.1):
        super().__init__()
        inner_dim = heads * dim_head
        self.heads = heads
        self.dropout = dropout
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))

    def forward(self, x):
        q, k, v = self.to_qkv(x).chunk(3, dim=-1)
        shape = (x.size(0), x.size(1), self.heads, -1)
        q, k, v = [t.reshape(shape).transpose(1, 2) for t in (q, k, v)]
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        out = out.transpose(1, 2).reshape(x.size(0), x.size(1), -1)
        return self.to_out(out)


class AdaLNBlock(nn.Module):
    def __init__(self, dim=192, heads=16, dim_head=64, mlp_dim=2048, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn = CausalAttention(dim, heads, dim_head, dropout)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, dim),
            nn.Dropout(dropout),
        )
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        nn.init.zeros_(self.adaLN[-1].weight)
        nn.init.zeros_(self.adaLN[-1].bias)

    def forward(self, x, c):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN(
            c
        ).chunk(6, dim=-1)

        modulate = lambda x, shift, scale: x * (1 + scale) + shift
        x = x + gate_msa * self.attn(modulate(self.norm1(x), shift_msa, scale_msa))
        x = x + gate_mlp * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))

        return x


class Predictor(nn.Module):
    def __init__(
        self,
        dim=192,
        depth=6,
        heads=16,
        dim_head=64,
        mlp_dim=2048,
        dropout=0.1,
        history_size=3,
    ):
        super().__init__()
        self.pos_embedding = nn.Parameter(torch.randn(1, history_size, dim))
        self.dropout = nn.Dropout(0.0)
        self.blocks = nn.ModuleList(
            [AdaLNBlock(dim, heads, dim_head, mlp_dim, dropout) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(dim, eps=1e-6)

    def forward(self, x, c):
        x = self.dropout(x + self.pos_embedding[:, : x.size(1)])
        for block in self.blocks:
            x = block(x, c)
        return self.norm(x)


def make_projector(dim=192, hidden_dim=2048):
    return nn.Sequential(
        nn.Linear(dim, hidden_dim),
        nn.BatchNorm1d(hidden_dim),
        nn.GELU(),
        nn.Linear(hidden_dim, dim),
    )


class LeWorldModel(nn.Module):
    def __init__(self, action_dim=10, history_size=3, chunk=1):
        super().__init__()
        self.action_dim = action_dim
        self.chunk = chunk  # actions per prediction
        self.encoder = VisionTransformer(
            image_size=224,
            patch_size=14,  # 224 / 14 -> 16x16 = 256 patches
            num_layers=12,
            num_heads=3,
            hidden_dim=192,  # 192 % 3 == 0 -> head_dim = 64
            mlp_dim=768,  # convention: 4 * hidden_dim
            dropout=0.0,
            attention_dropout=0.0,
            norm_layer=partial(nn.LayerNorm, eps=1e-6),
        )
        self.encoder.heads = nn.Identity()
        self.projector = make_projector()

        self.action_encoder = ActionEmbedder(action_dim=chunk * action_dim, emb_dim=192)
        self.predictor = Predictor(history_size=history_size)
        self.pred_proj = make_projector()

        # guesses the actions between two latents, only used in training
        self.inverse = nn.Sequential(
            nn.Linear(2 * 192, 256), nn.GELU(), nn.Linear(256, chunk * action_dim)
        )
        # for the planning cost, computed after training
        self.register_buffer("whiten", torch.eye(192))

    def encode(self, x):
        shape = x.shape[:-3]
        cls = self.encoder(x.reshape(-1, *x.shape[-3:]))
        return self.projector(cls).reshape(*shape, -1)

    def predict(self, z, actions):
        pred = self.predictor(z, self.action_encoder(actions))
        return self.pred_proj(pred.flatten(0, 1)).reshape(*z.shape)

    def rollout(self, z, past_actions, actions):
        # z: (1 or N, H, D), past_actions: (1 or N, H - 1, A), actions: (N, T, A)
        # -> (N, T, D), every prediction is fed back in as history
        z = z.expand(actions.size(0), -1, -1)
        past = past_actions.expand(actions.size(0), -1, -1)

        latents = []
        for action in actions.unbind(dim=1):
            act = torch.cat([past, action[:, None]], dim=1)
            # the same precision as in training: whitening magnifies rounding errors
            with torch.autocast(z.device.type, torch.bfloat16):
                pred = self.predict(z, act)[:, -1:].float()
            z = torch.cat([z[:, 1:], pred], dim=1)
            past = act[:, 1:]
            latents.append(z[:, -1])
        return torch.stack(latents, dim=1)

    def forward(self, obs, actions):
        # obs: (B, T + 1, 3, H, W), actions: (B, T, A)
        # -> latents (B, T + 1, D) and predictions (B, T, D) of latents[:, 1:]
        embd = self.encode(obs)
        return embd, self.predict(embd[:, :-1], actions)

    def inverse_loss(self, embd, actions):
        """Keeps what the actions change in the latents, even if it's only a few pixels."""
        logits = self.inverse(torch.cat([embd[:, :-1], embd[:, 1:]], dim=-1))
        shape = (-1, self.action_dim)  # one-hot, `chunk` per prediction
        return F.cross_entropy(logits.reshape(shape), actions.reshape(shape))

    def loss(self, obs, actions, lambd=0.1, n_layouts=1):
        with torch.autocast(obs.device.type, torch.bfloat16):
            embd, embd_next = self(obs, actions)
        embd, embd_next = embd.float(), embd_next.float()

        pred_loss = F.mse_loss(embd[:, 1:], embd_next)
        # per layout, so telling layouts apart doesn't help to look Gaussian
        reg_loss = SIGReg(embd.unflatten(0, (n_layouts, -1)).transpose(1, 2))
        inverse_loss = self.inverse_loss(embd, actions)
        loss = pred_loss + lambd * reg_loss + inverse_loss
        return loss, pred_loss, reg_loss, inverse_loss

    @torch.no_grad()
    def recalibrate(self, loader):
        """Recompute batch norm running stats with dropout off, so eval mode
        matches the batch statistics the model was trained with."""
        device = next(self.parameters()).device
        bns = [m for m in self.modules() if isinstance(m, nn.BatchNorm1d)]

        self.eval()
        for bn in bns:
            bn.reset_running_stats()
            bn.momentum = None  # cumulative average over the whole loader
            bn.train()

        for batch in loader:
            self(to_obs(batch["obs"].to(device)), batch["actions"].to(device))

        for bn in bns:
            bn.momentum = 0.1
        return self.eval()


if __name__ == "__main__":
    model = LeWorldModel(history_size=5, action_dim=10)
    model.eval()

    obs = torch.randn(1, 5, 3, 224, 224)  # 5 frames
    print(model.encode(obs).shape)

    obs = torch.randn(1, 6, 3, 224, 224)  # one more frame than actions
    act = torch.eye(10)[torch.randint(10, (1, 5))]
    print([x.shape for x in model(obs, act)])

    print(model.loss(obs, act))
