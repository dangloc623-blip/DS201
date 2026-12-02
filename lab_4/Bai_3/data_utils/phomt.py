import json
import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence

from .vocab import Vocab


def collate_fn(items: list[dict]) -> dict:
    en_sents = [item["english"] for item in items]
    vi_sents = [item["vietnamese"] for item in items]

    en_lengths = torch.tensor([len(s) for s in en_sents], dtype=torch.long)
    vi_lengths = torch.tensor([len(s) for s in vi_sents], dtype=torch.long)

    en_padded = pad_sequence(en_sents, batch_first=True, padding_value=0)
    vi_padded = pad_sequence(vi_sents, batch_first=True, padding_value=0)

    return {
        "english": en_padded,
        "vietnamese": vi_padded,
        "english_lengths": en_lengths,
        "vietnamese_lengths": vi_lengths,
    }


class PhoMTDataset(Dataset):
    def __init__(self, path: str, vocab: Vocab):
        super().__init__()
        with open(path, "r", encoding="utf-8") as f:
            self.data = json.load(f)
        self.vocab = vocab

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, index: int) -> dict:
        item = self.data[index]
        en_sentence = item["english"]
        vi_sentence = item["vietnamese"]

        encoded_en = self.vocab.encode_sentence(en_sentence, "english")
        encoded_vi = self.vocab.encode_sentence(vi_sentence, "vietnamese")

        return {
            "english": encoded_en,
            "vietnamese": encoded_vi,
        }
