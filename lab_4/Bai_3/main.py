import argparse
import os
from shutil import copyfile
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from data_utils import Vocab, PhoMTDataset, collate_fn
from models import Seq2seqLSTM

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def find_file(paths: list[str]) -> str:
    for path in paths:
        if os.path.exists(path):
            return path
    return paths[0]


def lcs_length(ref_tokens: list[str], hyp_tokens: list[str]) -> int:
    m, n = len(ref_tokens), len(hyp_tokens)
    if m == 0 or n == 0:
        return 0
    prev = [0] * (n + 1)
    curr = [0] * (n + 1)
    for i in range(1, m + 1):
        r_tok = ref_tokens[i - 1]
        for j in range(1, n + 1):
            if r_tok == hyp_tokens[j - 1]:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = prev[j] if prev[j] >= curr[j - 1] else curr[j - 1]
        prev, curr = curr, [0] * (n + 1)
    return prev[n]


def compute_rouge_l(reference: str, hypothesis: str) -> float:
    ref_tokens = reference.strip().split()
    hyp_tokens = hypothesis.strip().split()
    if not ref_tokens or not hyp_tokens:
        return 0.0

    lcs = lcs_length(ref_tokens, hyp_tokens)
    if lcs == 0:
        return 0.0

    precision = lcs / len(hyp_tokens)
    recall = lcs / len(ref_tokens)
    return 2.0 * precision * recall / (precision + recall)


def train(
    epoch: int,
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    grad_clip: float = 1.0,
) -> float:
    model.train()
    running_loss = []

    with tqdm(dataloader, desc=f"Epoch {epoch} - Training", unit="it") as pbar:
        for items in pbar:
            input_ids = items["english"].to(device)
            output_ids = items["vietnamese"].to(device)
            input_lengths = items["english_lengths"]

            optimizer.zero_grad()
            loss = model(input_ids, output_ids, input_lengths)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            running_loss.append(loss.item())
            pbar.set_postfix(loss=f"{np.mean(running_loss):.4f}")

    return float(np.mean(running_loss))


@torch.no_grad()
def evaluate_metrics(
    epoch: int,
    model: nn.Module,
    dataloader: DataLoader,
    max_len: int = 100,
) -> dict:
    model.eval()
    rouge_l_scores = []
    samples = []

    with tqdm(dataloader, desc=f"Epoch {epoch} - Evaluating", unit="it") as pbar:
        for items in pbar:
            input_ids = items["english"].to(device)
            output_ids = items["vietnamese"].to(device)
            input_lengths = items["english_lengths"]

            predicted_ids = model.predict(input_ids, input_lengths, max_len=max_len)

            refs = model.vocab.decode_sentence(output_ids, "vietnamese")
            hypos = model.vocab.decode_sentence(predicted_ids, "vietnamese")

            for ref, hypo in zip(refs, hypos):
                score = compute_rouge_l(ref, hypo)
                rouge_l_scores.append(score)
                if len(samples) < 5:
                    samples.append({"ref": ref, "hypo": hypo, "rouge-L": score})

            pbar.set_postfix(rouge_L=f"{np.mean(rouge_l_scores):.4f}")

    avg_rouge_l = float(np.mean(rouge_l_scores)) if rouge_l_scores else 0.0
    return {
        "scores": {"rouge-L": avg_rouge_l},
        "samples": samples,
    }


def save_checkpoint(dict_to_save: dict, checkpoint_path: str) -> None:
    os.makedirs(checkpoint_path, exist_ok=True)
    torch.save(dict_to_save, os.path.join(checkpoint_path, "last_model.pth"))


def main(
    d_model: int = 256,
    n_encoder: int = 3,
    n_decoder: int = 3,
    dropout: float = 0.1,
    batch_size: int = 32,
    learning_rate: float = 0.001,
    allowed_patience: int = 5,
    max_epochs: int = 50,
    max_len: int = 100,
    train_path: str | None = None,
    dev_path: str | None = None,
    test_path: str | None = None,
    checkpoint_path: str = "./checkpoints/bai_3",
):
    print(f"Using device: {device}")

    if train_path is None:
        train_path = find_file([
            "../../data/data_lab_4/small-train.json",
            "../data/data_lab_4/small-train.json",
            "./data/data_lab_4/small-train.json",
            "datasets/small-train.json",
        ])
    if dev_path is None:
        dev_path = find_file([
            "../../data/data_lab_4/small-dev.json",
            "../data/data_lab_4/small-dev.json",
            "./data/data_lab_4/small-dev.json",
            "datasets/small-dev.json",
        ])
    if test_path is None:
        test_path = find_file([
            "../../data/data_lab_4/small-test.json",
            "../data/data_lab_4/small-test.json",
            "./data/data_lab_4/small-test.json",
            "datasets/small-test.json",
        ])

    print("Building vocab ...")
    vocab = Vocab(train_path, src_language="english", tgt_language="vietnamese")
    print(f"Source vocab size: {vocab.total_src_tokens} | Target vocab size: {vocab.total_tgt_tokens}")

    print("Loading datasets ...")
    train_dataset = PhoMTDataset(train_path, vocab)
    dev_dataset = PhoMTDataset(dev_path, vocab)
    test_dataset = PhoMTDataset(test_path, vocab)
    print(f"Train: {len(train_dataset)} | Dev: {len(dev_dataset)} | Test: {len(test_dataset)}")

    train_dataloader = DataLoader(
        dataset=train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_fn,
    )
    dev_dataloader = DataLoader(
        dataset=dev_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
    )
    test_dataloader = DataLoader(
        dataset=test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
    )

    print("Initializing Seq2seqLSTM (Luong Attention) model ...")
    model = Seq2seqLSTM(
        d_model=d_model,
        n_encoder=n_encoder,
        n_decoder=n_decoder,
        dropout=dropout,
        vocab=vocab,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    best_score = -1.0
    patience = 0

    for epoch in range(1, max_epochs + 1):
        train_loss = train(epoch, model, train_dataloader, optimizer)
        results = evaluate_metrics(epoch, model, dev_dataloader, max_len=max_len)
        scores = results["scores"]
        score = scores["rouge-L"]

        print(f"Epoch {epoch} | Train Loss: {train_loss:.4f} | Dev ROUGE-L: {score:.4f}")

        is_the_best_model = False
        if score > best_score:
            best_score = score
            patience = 0
            is_the_best_model = True
        else:
            patience += 1

        save_checkpoint(
            {
                "epoch": epoch,
                "best_score": best_score,
                "patience": patience,
                "state_dict": model.state_dict(),
                "optimizer": optimizer.state_dict(),
            },
            checkpoint_path,
        )

        if is_the_best_model:
            copyfile(
                os.path.join(checkpoint_path, "last_model.pth"),
                os.path.join(checkpoint_path, "best_model.pth"),
            )
            print(f"Saved new best model (ROUGE-L: {best_score:.4f})")

        if patience >= allowed_patience:
            print("Patience reached! Training completed.")
            break

    best_model_path = os.path.join(checkpoint_path, "best_model.pth")
    if os.path.exists(best_model_path):
        checkpoint = torch.load(best_model_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["state_dict"])
        print(f"Loaded best model from epoch {checkpoint['epoch']} (Dev ROUGE-L: {checkpoint['best_score']:.4f})")

    test_results = evaluate_metrics(epoch, model, test_dataloader, max_len=max_len)
    print(f"Test ROUGE-L: {test_results['scores']['rouge-L']:.4f}")
    print("\nSample translations on test set:")
    for i, sample in enumerate(test_results["samples"], 1):
        print(f"[{i}] Ref : {sample['ref']}")
        print(f"    Hypo: {sample['hypo']}")
        print(f"    ROUGE-L: {sample['rouge-L']:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BTTH4 - Bai 3: Seq2Seq LSTM + Luong Attention (En -> Vi)")
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--max_epochs", type=int, default=50)
    parser.add_argument("--max_len", type=int, default=100)
    parser.add_argument("--checkpoint_path", type=str, default="./checkpoints/bai_3")
    args = parser.parse_args()

    main(
        d_model=args.d_model,
        n_encoder=3,
        n_decoder=3,
        dropout=args.dropout,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        allowed_patience=args.patience,
        max_epochs=args.max_epochs,
        max_len=args.max_len,
        checkpoint_path=args.checkpoint_path,
    )
