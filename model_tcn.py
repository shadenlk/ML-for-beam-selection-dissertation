import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalBlock(nn.Module):

    def __init__(self, in_ch, out_ch, kernel_size, dilation, dropout):
        super().__init__()

        pad = (kernel_size - 1) * dilation

        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, padding=pad, dilation=dilation)
        self.bn1   = nn.BatchNorm1d(out_ch)
        self.drop1 = nn.Dropout(dropout)

        self.residual = (
            nn.Conv1d(in_ch, out_ch, kernel_size=1)
            if in_ch != out_ch else nn.Identity()
        )

        self.pad = pad

    def forward(self, x):
        out = self.conv1(x)[:, :, : x.size(2)]
        out = self.drop1(F.relu(self.bn1(out)))

        return F.relu(out + self.residual(x))   


class BeamTCN(nn.Module):
    def __init__(self, num_cont, num_cat, cat_cardinalities,
                 emb_dim=4, num_classes=10,
                 num_channels=32, num_levels=3,
                 kernel_size=3, dropout=0.2):
        
        super().__init__()

        self.emb_layers = nn.ModuleList([
            nn.Embedding(card + 1, emb_dim)
            for card in cat_cardinalities
        ])

        in_ch = num_cont +(num_cat * emb_dim)

        blocks = []
        ch_in  = in_ch
        for level in range(num_levels):
            dilation = 2 ** level
            blocks.append(
                TemporalBlock(ch_in, num_channels, kernel_size, dilation, dropout)
            )
            ch_in = num_channels
        self.tcn = nn.Sequential(*blocks)

        self.drop = nn.Dropout(dropout)
        self.fc  = nn.Linear(num_channels * 2, num_classes)

    def forward(self, x_cont, x_cat):


        emb_list = [emb(x_cat[:, :, j]) for j, emb in enumerate(self.emb_layers)]
        x_emb = torch.cat(emb_list, dim=-1)

        x = torch.cat([x_cont, x_emb], dim=-1)
        x = x.permute(0, 2, 1)

        x = self.tcn(x)

        x_avg = x.mean(dim=-1)
        x_max = x.amax(dim=-1)
        x = torch.cat([x_avg, x_max], dim=-1)

        x = torch.cat([x_avg, x_max], dim=-1)
        return self.fc(self.drop(x))
