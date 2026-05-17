import torch
import torch.nn as nn
import torch.nn.functional as F


class BeamCNN(nn.Module):

    def __init__(
        self,
        num_cont: int,
        num_cat: int,
        cat_cardinalities: list[int],
        emb_dim: int = 6,
        num_classes: int = 10,
    ):
        super().__init__()

        self.emb_layers = nn.ModuleList(
            [nn.Embedding(card + 1, emb_dim) for card in cat_cardinalities]
        )

        in_channels = num_cont  + (num_cat * emb_dim)

        self.conv1 = nn.Conv1d(in_channels, 64, kernel_size=3, padding=1)
        self.bn1   = nn.BatchNorm1d(64)

        self.conv2 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.bn2   = nn.BatchNorm1d(128)

        self.fc1 = nn.Linear(128, 32)
        self.dropout = nn.Dropout(0.4)
        self.fc2 = nn.Linear(32, num_classes)


    def forward(self, x_cont, x_cat):
        B, T, _ = x_cont.shape

        emb_out = []
        for j, emb in enumerate(self.emb_layers):
            emb_out.append(emb(x_cat[:, :, j]))

        x_emb = torch.cat(emb_out, dim=-1)

        x = torch.cat([x_cont, x_emb], dim=-1) 
        x = x.transpose(1, 2)

        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))

        x = x.mean(dim=-1)

        x = F.relu(self.fc1(x))
        x = self.dropout(x)

        return self.fc2(x)

