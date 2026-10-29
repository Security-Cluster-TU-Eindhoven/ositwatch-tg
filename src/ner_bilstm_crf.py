import math
import torch
from torchcrf import CRF

import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Active-Passive Loss: Normalised Focal Loss (active) + Reverse Cross-Entropy (passive)
# ---------------------------------------------------------------------------

def _nfl_rce_loss(logits, labels, mask, alpha=1.0, beta=1.0, gamma=0.5, A=1e-4):
    C      = logits.size(-1)
    probs  = F.softmax(logits, dim=-1).clamp(min=1e-9)   # clamp to avoid log(0)
    log_p  = torch.log(probs)
    labels_idx = labels.unsqueeze(-1)

    # NFL improves prediction of hard examples
    fl_all = -(1 - probs) ** gamma * log_p
    fl_y   = fl_all.gather(-1, labels_idx).squeeze(-1)
    fl_sum = fl_all.sum(dim=-1).clamp(min=1e-9)
    nfl    = fl_y / fl_sum

    # RCE limits the impact of noisy labels
    log_q = torch.full_like(logits, math.log(A))
    log_q.scatter_(-1, labels_idx,
                   math.log(max(1.0 - (C - 1) * A, 1e-9)))
    rce = -(probs * log_q).sum(dim=-1)

    loss = (alpha * nfl + beta * rce) * mask.float()
    return loss.sum() / mask.float().sum().clamp(min=1)


# ---------------------------------------------------------------------------
# NER head: BiLSTM -> CRF
# ---------------------------------------------------------------------------

class NER_BiLSTM_CRF(nn.Module):
    def __init__(self, hidden_dim, num_labels, num_lstm_layers=1, dropout=0.1,
                 n_prefix=1,
                 loss_fn="crf",
                 apl_alpha=1.0, apl_beta=1.0, apl_gamma=0.5, apl_lambda=0.5):
        super().__init__()
        self.hidden_dim  = hidden_dim
        self.num_labels  = num_labels
        self.n_prefix    = n_prefix
        self.loss_fn     = loss_fn    # "crf" | "apl"
        self.apl_alpha   = apl_alpha  # NFL weight
        self.apl_beta    = apl_beta   # RCE weight
        self.apl_gamma   = apl_gamma  # focal gamma in NFL
        self.apl_lambda  = apl_lambda # weight of APL vs. CRF loss

        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim // 2,
            num_layers=num_lstm_layers,
            batch_first=True,
            bidirectional=True
        )

        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, num_labels)
        self.crf = CRF(num_labels, batch_first=True)

    def extract_features(self, feature_embeddings):
        x, _ = self.lstm(feature_embeddings)
        return self.dropout(x)

    # training loss
    def forward(self, feature_embeddings, attention_mask, labels):
        logits = self.fc(self.extract_features(feature_embeddings))[:, self.n_prefix:-1, :]
        labels_copy = labels.clone()
        mask = (attention_mask[:, self.n_prefix:-1].bool()
                & (labels[:, self.n_prefix:-1] != -100))
        mask[:, 0] = attention_mask[:, self.n_prefix].bool()
        labels_copy[labels_copy == -100] = 0
        labels_fixed = labels_copy[:, self.n_prefix:-1]

        # CRF and APL losses can turn NaN under fp16, so compute them in fp32
        device_type = "cuda" if logits.is_cuda else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            logits_fp32 = logits.float()
            crf_nll = -self.crf(logits_fp32, labels_fixed, mask=mask, reduction='mean')
            if self.loss_fn == "apl":
                apl = _nfl_rce_loss(logits_fp32, labels_fixed, mask,
                                    self.apl_alpha, self.apl_beta, self.apl_gamma)
                return crf_nll + self.apl_lambda * apl
            return crf_nll

    # CRF decoding from features of extract_features, padded to the window length
    def decode(self, features, attention_mask):
        logits = self.fc(features)[:, self.n_prefix:-1, :]
        max_len = logits.size(1)
        mask = attention_mask[:, self.n_prefix:-1].bool()
        device_type = "cuda" if logits.is_cuda else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            predictions = self.crf.decode(logits.float(), mask=mask)
        return [p + [0] * (max_len - len(p)) for p in predictions]
