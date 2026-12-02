import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

from data_utils import Vocab


class Seq2seqLSTM(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_encoder: int,
        n_decoder: int,
        dropout: float,
        vocab: Vocab,
    ):
        super().__init__()

        assert n_encoder == n_decoder, (
            f"Encoder ({n_encoder}) and decoder ({n_decoder}) layer counts must match "
            "when passing encoder states directly to decoder."
        )

        self.vocab = vocab
        self.d_model = d_model
        self.n_encoder = n_encoder
        self.n_decoder = n_decoder

        self.src_embedding = nn.Embedding(
            num_embeddings=vocab.total_src_tokens,
            embedding_dim=d_model,
            padding_idx=vocab.pad_idx,
        )
        self.encoder = nn.LSTM(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=n_encoder,
            batch_first=True,
            dropout=dropout if n_encoder > 1 else 0.0,
            bidirectional=False,
        )

        self.tgt_embedding = nn.Embedding(
            num_embeddings=vocab.total_tgt_tokens,
            embedding_dim=d_model,
            padding_idx=vocab.pad_idx,
        )
        self.decoder = nn.LSTM(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=n_decoder,
            batch_first=True,
            dropout=dropout if n_decoder > 1 else 0.0,
            bidirectional=False,
        )

        self.dropout = nn.Dropout(dropout)
        self.output_head = nn.Linear(
            in_features=d_model,
            out_features=vocab.total_tgt_tokens,
        )
        self.loss_fn = nn.CrossEntropyLoss(ignore_index=vocab.pad_idx)

    def encode(
        self,
        x: torch.Tensor,
        x_lengths: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        embedded_x = self.dropout(self.src_embedding(x))
        if x_lengths is not None:
            packed = pack_padded_sequence(
                embedded_x,
                x_lengths.cpu(),
                batch_first=True,
                enforce_sorted=False,
            )
            _, (hidden, cell) = self.encoder(packed)
        else:
            _, (hidden, cell) = self.encoder(embedded_x)
        return hidden, cell

    def forward(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        x_lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden, cell = self.encode(x, x_lengths)

        dec_input = y[:, :-1]
        dec_target = y[:, 1:]

        embedded_y = self.dropout(self.tgt_embedding(dec_input))
        dec_outputs, _ = self.decoder(embedded_y, (hidden, cell))
        logits = self.output_head(self.dropout(dec_outputs))

        loss = self.loss_fn(
            logits.reshape(-1, self.vocab.total_tgt_tokens),
            dec_target.reshape(-1),
        )
        return loss

    @torch.no_grad()
    def predict(
        self,
        x: torch.Tensor,
        x_lengths: torch.Tensor | None = None,
        max_len: int = 100,
    ) -> torch.Tensor:
        self.eval()
        bs = x.size(0)
        hidden, cell = self.encode(x, x_lengths)

        y_t = torch.full(
            (bs, 1),
            fill_value=self.vocab.bos_idx,
            dtype=torch.long,
            device=x.device,
        )
        finished = torch.zeros(bs, dtype=torch.bool, device=x.device)
        outputs = []

        for _ in range(max_len):
            embedded_y = self.tgt_embedding(y_t)
            dec_out, (hidden, cell) = self.decoder(embedded_y, (hidden, cell))
            logits = self.output_head(dec_out[:, -1, :])

            next_token = logits.argmax(dim=-1)
            outputs.append(next_token.unsqueeze(1))

            finished |= next_token == self.vocab.eos_idx
            if finished.all():
                break

            y_t = next_token.unsqueeze(1)

        return torch.cat(outputs, dim=1)
