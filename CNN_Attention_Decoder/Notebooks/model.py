"""
Model definition: ImageNet-pretrained ResNet34 encoder + BiGRU, and a GRU decoder with
location-aware additive attention (the CNN + attention decoder approach).

This is the SAME architecture as section 3 of training.ipynb, so the weights in
cnn_attn_best.pt load into it. Kept self-contained (no dependency on common.py) so the demo
only needs torch and torchvision.

pretrained=True  : training, the ResNet starts from ImageNet weights (downloads them once)
pretrained=False : inference, the weights come from cnn_attn_best.pt, so no download is needed
"""
import random

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet34, ResNet34_Weights

# Special token ids. Must match common.py
PAD, SOS, EOS, UNK = 0, 1, 2, 3


class Encoder(nn.Module):
    def __init__(self, enc_dim, pretrained=True):
        super().__init__()
        # ImageNet-pretrained ResNet34: it already knows strokes, curves and corners
        net = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)

        # Our lines are grayscale (1 channel), ResNet expects colour (3 channels),
        # so add up the 3 colour filters of the first layer into a single filter
        conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
        if pretrained:
            conv1.weight.data = net.conv1.weight.data.sum(dim=1, keepdim=True)

        # layer2 and layer3 halve only the height, so the line keeps its horizontal resolution
        for layer in (net.layer2, net.layer3):
            layer[0].conv1.stride = (2, 1)
            layer[0].downsample[0].stride = (2, 1)

        # Stop after layer3: height 64 -> 4, width / 4, 256 channels
        self.cnn = nn.Sequential(conv1, net.bn1, net.relu, net.maxpool,
                                 net.layer1, net.layer2, net.layer3)
        self.proj = nn.Linear(256 * 4, enc_dim)            # 256 channels x 4 rows per column
        self.rnn = nn.GRU(enc_dim, enc_dim // 2, batch_first=True, bidirectional=True)

    def forward(self, x, widths):
        f = self.cnn(x)                                    # (B, C, 4, W/4)
        B, C, H, W = f.shape
        f = f.permute(0, 3, 1, 2).reshape(B, W, C * H)     # one vector per horizontal position
        f = self.rnn(self.proj(f))[0]                      # (B, W/4, enc_dim)
        # mask marks real positions (True) vs. white padding added when batching
        lengths = torch.clamp(torch.div(widths + 3, 4, rounding_mode="floor"), max=W).to(x.device)
        mask = torch.arange(W, device=x.device)[None, :] < lengths[:, None]
        return f, mask


class LocationAttention(nn.Module):
    """
    Location-aware additive attention. Besides the decoder state and the image features,
    the score also sees WHERE the attention was at the previous step, so the decoder
    can learn to move steadily along the line instead of jumping around.
    """
    def __init__(self, enc_dim, dec_dim, att_dim, n_filters=32, kernel=31):
        super().__init__()
        self.w_enc = nn.Linear(enc_dim, att_dim, bias=False)
        self.w_dec = nn.Linear(dec_dim, att_dim)
        # looks at a window of the previous attention map around each position
        self.loc_conv = nn.Conv1d(1, n_filters, kernel, padding=kernel // 2, bias=False)
        self.w_loc = nn.Linear(n_filters, att_dim, bias=False)
        self.v = nn.Linear(att_dim, 1, bias=False)

    def forward(self, enc, enc_proj, h, mask, prev_alpha):
        c = self.loc_conv(prev_alpha.unsqueeze(1))          # (B, n_filters, T)
        if c.requires_grad:
            # On Mac (MPS) the conv backward fails on a non-contiguous gradient, so make the gradient contiguous
            c.register_hook(lambda g: g.contiguous())
        loc = self.w_loc(c.transpose(1, 2))                 # (B, T, att_dim)                                                     # (B, T, att_dim)
        scores = self.v(torch.tanh(enc_proj + self.w_dec(h).unsqueeze(1) + loc)).squeeze(-1)
        scores = scores.masked_fill(~mask, -1e9)           # never attend to padding
        alpha = F.softmax(scores, dim=-1)                  # (B, W/4) attention weights
        context = torch.bmm(alpha.unsqueeze(1), enc).squeeze(1)
        return context, alpha


class Decoder(nn.Module):
    def __init__(self, vocab_size, enc_dim, dec_dim, emb_dim, att_dim, dropout):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        self.att = LocationAttention(enc_dim, dec_dim, att_dim)
        self.cell = nn.GRUCell(emb_dim + enc_dim, dec_dim)
        self.init_h = nn.Linear(enc_dim, dec_dim)
        self.out = nn.Linear(dec_dim + enc_dim, vocab_size)
        self.drop = nn.Dropout(dropout)

    def init_state(self, enc, mask):
        # start from the average of the real (non-padding) encoder positions
        m = mask.unsqueeze(-1).float()
        return torch.tanh(self.init_h((enc * m).sum(1) / m.sum(1).clamp(min=1)))

    def init_alpha(self, mask):
        # before the first character, attention is at the left edge of the line
        a = torch.zeros(mask.shape, device=mask.device)
        a[:, 0] = 1.0
        return a

    def step(self, y_prev, h, enc, enc_proj, mask, prev_alpha):
        context, alpha = self.att(enc, enc_proj, h, mask, prev_alpha)
        h = self.cell(torch.cat([self.drop(self.emb(y_prev)), context], dim=-1), h)
        logits = self.out(self.drop(torch.cat([h, context], dim=-1)))
        return logits, h, alpha


class CNNAttnOCR(nn.Module):
    def __init__(self, vocab_size, enc_dim=256, dec_dim=256, emb_dim=128, att_dim=256, dropout=0.2,
                 pretrained=True):
        super().__init__()
        self.encoder = Encoder(enc_dim, pretrained)
        self.decoder = Decoder(vocab_size, enc_dim, dec_dim, emb_dim, att_dim, dropout)
        self.char_drop = 0.2    # chance of hiding the previous character during training

    def forward(self, x, widths, tgt, tf_ratio=1.0):
        """Training pass. tgt starts with <sos>. Returns logits, attention weights and the encoder mask."""
        enc, mask = self.encoder(x, widths)
        enc_proj = self.decoder.att.w_enc(enc)             # computed once, reused at every step
        h = self.decoder.init_state(enc, mask)
        alpha = self.decoder.init_alpha(mask)
        y, outs, alphas = tgt[:, 0], [], []
        for t in range(tgt.size(1) - 1):
            logits, h, alpha = self.decoder.step(y, h, enc, enc_proj, mask, alpha)
            outs.append(logits)
            alphas.append(alpha)
            # teacher forcing: feed the true previous character, otherwise the model's own guess
            y = tgt[:, t + 1] if random.random() < tf_ratio else logits.argmax(-1)
            # hide some previous characters so the decoder cannot rely on the text alone
            if self.training and self.char_drop > 0:
                hide = torch.rand(y.shape, device=y.device) < self.char_drop
                y = y.masked_fill(hide, UNK)
        return torch.stack(outs, dim=1), torch.stack(alphas, dim=1), mask

    @torch.no_grad()
    def greedy_decode(self, x, widths, max_len):
        """Inference: no ground truth, pick the most likely character at each step."""
        enc, mask = self.encoder(x, widths)
        enc_proj = self.decoder.att.w_enc(enc)
        h = self.decoder.init_state(enc, mask)
        alpha = self.decoder.init_alpha(mask)
        y = torch.full((x.size(0),), SOS, dtype=torch.long, device=x.device)
        done = torch.zeros(x.size(0), dtype=torch.bool, device=x.device)
        seqs = []
        for _ in range(max_len):
            logits, h, alpha = self.decoder.step(y, h, enc, enc_proj, mask, alpha)
            y = logits.argmax(-1)
            seqs.append(y)
            done |= y == EOS
            if done.all():
                break
        return torch.stack(seqs, dim=1).tolist()
