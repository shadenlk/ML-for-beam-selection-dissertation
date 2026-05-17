import torch
import torch.nn as nn
import torch.nn.functional as F

class BeamLSTM(nn.Module):
    def __init__(self, num_cont, num_cat, cat_cardinalities,
                 emb_dim=4, num_classes=10,
                 hidden_size=64, num_layers=2, dropout=0.2):

        super().__init__()

        self.emb_layers = nn.ModuleList([
            nn.Embedding(card + 1, emb_dim)
            for card in cat_cardinalities
        ])

        in_size = num_cont + (num_cat * emb_dim)

        self.lstm = nn.LSTM(
            input_size=in_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.drop = nn.Dropout(dropout)

        self.fc1 = nn.Linear(hidden_size * 2, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x_cont, x_cat):

        emb_list = [emb(x_cat[:, :, j]) for j, emb in enumerate(self.emb_layers)]
        x_emb = torch.cat(emb_list, dim=-1)

        x = torch.cat([x_cont, x_emb], dim=-1)

        out, (h_n, _) = self.lstm(x)

        last = h_n[-1]

        avg = out.mean(dim=1)

        x = torch.cat([last, avg], dim=-1)
        x = self.drop(F.relu(self.fc1(x)))
        return self.fc2(x)
