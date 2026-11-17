"""Trening minimalnego JEPA (self-supervised) na parach (obs_t, obs_{t+k})."""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mag_bb.jepa.dataset import (  # noqa: E402
    MaterializedJepaDataset,
    filter_shard_paths,
    select_balanced_shards,
    split_shard_paths,
)
from mag_bb.jepa.model import JEPAModel  # noqa: E402
from mag_bb.jepa.progress import Heartbeat, log  # noqa: E402


def parse_ks(raw: str) -> tuple[int, ...]:
    ks = tuple(int(x.strip()) for x in raw.split(",") if x.strip())
    if not ks or any(k <= 0 for k in ks):
        raise argparse.ArgumentTypeError("ks musi być lista dodatnich intów, np. 1,2,3,4,5")
    return ks


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--data",
        type=Path,
        default=ROOT / "data" / "jepa" / "transitions",
        help="Katalog ze shardami .pt",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=ROOT / "runs" / "jepa",
        help="Katalog na checkpointy i log",
    )
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument(
        "--weight-decay",
        type=float,
        default=0.01,
        help="AdamW weight decay (0 przy resume, żeby nie ściągać wag v1)",
    )
    p.add_argument(
        "--grad-clip",
        type=float,
        default=0.0,
        help="Max norma gradientu (0 = wyłączone). Przy resume: 1.0",
    )
    p.add_argument(
        "--cosine",
        action="store_true",
        help="Cosine decay LR do 0.1× startu przez --epochs",
    )
    p.add_argument("--latent-dim", type=int, default=256)
    p.add_argument("--ema-momentum", type=float, default=0.996)
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--ks",
        type=parse_ks,
        default=parse_ks("1,2,3,4,5"),
        help="Horyzonty k w datasetcie",
    )
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument(
        "--log-every-sec",
        type=float,
        default=30.0,
        help="Co ile sekund logować postęp epoki (domyślnie 30)",
    )
    p.add_argument(
        "--log-every-batches",
        type=int,
        default=50,
        help="Co ile batchy logować postęp epoki (domyślnie 50)",
    )
    p.add_argument(
        "--patience",
        type=int,
        default=5,
        help="Early stopping: ile epok bez poprawy val zanim stop (0=wyłączone)",
    )
    p.add_argument(
        "--min-delta",
        type=float,
        default=1e-4,
        help="Minimalna poprawa val_loss żeby liczyć jako lepszy wynik",
    )
    p.add_argument(
        "--max-samples",
        type=int,
        default=12000,
        help="Próbki train w RAM fp16 (0=lazy load shardów, wolne na CPU)",
    )
    p.add_argument(
        "--max-val-samples",
        type=int,
        default=2000,
        help="Próbki val w RAM fp16 (0=lazy load)",
    )
    p.add_argument(
        "--max-shards",
        type=int,
        default=20,
        help="Maks. liczba shardów (domyślnie 20 — balans jakość/RAM)",
    )
    p.add_argument(
        "--max-train-batches",
        type=int,
        default=15,
        help="Maks. batchy treningowe na epokę (~3–4k próbek przy batch=128)",
    )
    p.add_argument(
        "--max-val-batches",
        type=int,
        default=5,
        help="Maks. batchy walidacyjne na epokę",
    )
    p.add_argument(
        "--exclude-random",
        action="store_true",
        help="Pomiń shardy z random w nazwie (gorsza jakość danych)",
    )
    p.add_argument(
        "--prefer-substr",
        type=str,
        default=None,
        help="Przy --max-shards: najpierw shardy z tym fragmentem nazwy (np. drefsante)",
    )
    p.add_argument(
        "--balance-substrs",
        type=str,
        default=None,
        help="Równy udział grup shardów, np. scripted_vs_scripted,drefsante",
    )
    p.add_argument(
        "--only-substr",
        type=str,
        default=None,
        help="Tylko shardy z tym fragmentem nazwy (np. drefsante)",
    )
    p.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Kontynuuj trening z checkpointu best.pt",
    )
    p.add_argument(
        "--cache-shards",
        type=int,
        default=1,
        help="Ile shardów trzymać w RAM podczas treningu (lazy load)",
    )
    p.add_argument(
        "--pin",
        type=Path,
        default=None,
        help="Po treningu zapisz ścieżkę best.pt do pliku pin (np. runs/jepa/v2/BEST_CHECKPOINT)",
    )
    return p.parse_args()


def run_epoch(
    model: JEPAModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    *,
    ema_momentum: float,
    grad_clip: float,
    train: bool,
    epoch: int,
    total_epochs: int,
    phase: str,
    log_every_sec: float,
    log_every_batches: int,
    max_batches: int | None = None,
) -> float:
    model.train(train)
    total_loss = 0.0
    n_batches = 0
    n_cap = min(len(loader), max_batches) if max_batches is not None else len(loader)
    heartbeat = Heartbeat(log_every_sec)
    t0 = time.monotonic()

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for spatial_t, non_spatial_t, spatial_tk, non_spatial_tk in loader:
            if max_batches is not None and n_batches >= max_batches:
                break
            spatial_t = spatial_t.to(device)
            non_spatial_t = non_spatial_t.to(device)
            spatial_tk = spatial_tk.to(device)
            non_spatial_tk = non_spatial_tk.to(device)

            if train:
                optimizer.zero_grad(set_to_none=True)

            pred_z, z_tk = model(
                spatial_t, non_spatial_t, spatial_tk, non_spatial_tk
            )
            loss = F.mse_loss(pred_z, z_tk)

            if train:
                loss.backward()
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        list(model.context_encoder.parameters())
                        + list(model.predictor.parameters()),
                        grad_clip,
                    )
                optimizer.step()
                model.update_target_encoder(ema_momentum)

            total_loss += loss.item()
            n_batches += 1

            if n_batches == 1 or n_batches % log_every_batches == 0:
                avg = total_loss / n_batches
                pct = 100.0 * n_batches / max(n_cap, 1)
                heartbeat.ping(
                    f"ep {epoch}/{total_epochs} {phase} "
                    f"batch {n_batches}/{n_cap} ({pct:.0f}%) "
                    f"loss={avg:.6f} elapsed={time.monotonic() - t0:.0f}s"
                )
            else:
                avg = total_loss / n_batches
                heartbeat.maybe_log(
                    f"ep {epoch}/{total_epochs} {phase} "
                    f"batch {n_batches}/{n_cap} loss={avg:.6f}"
                )

    elapsed = time.monotonic() - t0
    avg_loss = total_loss / max(n_batches, 1)
    log(
        f"ep {epoch}/{total_epochs} {phase} done: "
        f"{n_batches} batchy, loss={avg_loss:.6f}, {elapsed:.1f}s"
    )
    return avg_loss


def main() -> int:
    args = parse_args()
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Urządzenie: {device}")

    exclude = ("random",) if args.exclude_random else None
    log(f"Podział shardów train/val (val_fraction={args.val_fraction})...")
    all_shards = filter_shard_paths(
        list(args.data.glob("*.pt")) if args.data.is_dir() else [args.data],
        exclude_substr=exclude,
        only_substr=args.only_substr,
    )
    if args.max_shards is not None and len(all_shards) > args.max_shards:
        if args.balance_substrs:
            groups = tuple(s.strip() for s in args.balance_substrs.split(",") if s.strip())
            all_shards = select_balanced_shards(
                all_shards,
                args.max_shards,
                groups,
                seed=args.seed,
            )
        else:
            from mag_bb.jepa.dataset import select_shards

            all_shards = select_shards(
                all_shards,
                args.max_shards,
                prefer_substr=args.prefer_substr,
            )
    train_shards, val_shards = split_shard_paths(
        all_shards, val_fraction=args.val_fraction, seed=args.seed,
    )
    log(f"Shardy: train={len(train_shards)}, val={len(val_shards)}")

    if args.max_samples > 0:
        train_ds = MaterializedJepaDataset(
            train_shards, ks=args.ks, max_samples=args.max_samples, seed=args.seed,
        )
        val_ds = MaterializedJepaDataset(
            val_shards,
            ks=args.ks,
            max_samples=args.max_val_samples,
            seed=args.seed + 1,
        )
    else:
        from mag_bb.jepa.dataset import JepaTransitionDataset

        train_ds = JepaTransitionDataset(
            train_shards, ks=args.ks, cache_shards=args.cache_shards,
        )
        val_ds = JepaTransitionDataset(
            val_shards, ks=args.ks, cache_shards=args.cache_shards,
        )

    sample_sp, sample_nsp, _, _ = train_ds[0]
    log(
        f"Kształty: spatial={tuple(sample_sp.shape)}, "
        f"non_spatial={tuple(sample_nsp.shape)}, latent_dim={args.latent_dim}"
    )
    model = JEPAModel(
        spatial_channels=sample_sp.shape[0],
        spatial_hw=(sample_sp.shape[1], sample_sp.shape[2]),
        non_spatial_dim=sample_nsp.shape[0],
        latent_dim=args.latent_dim,
    ).to(device)

    if args.resume is not None and args.resume.is_file():
        resume_ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(resume_ckpt["model"])
        log(f"Wznowiono wagi z {args.resume}")
        if args.lr >= 1e-4:
            log(
                f"Uwaga: resume przy lr={args.lr:g}. "
                "Run 3e-4 (#83) podniósł train i val po ep. 1. Do finetune: --lr 1e-5."
            )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    optimizer = torch.optim.AdamW(
        list(model.context_encoder.parameters()) + list(model.predictor.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = None
    if args.cosine:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(args.epochs, 1), eta_min=args.lr * 0.1,
        )
        log(f"LR cosine: {args.lr:g} → {args.lr * 0.1:g} w {args.epochs} epokach")

    run_dir = args.out / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict] = []

    n_params = sum(p.numel() for p in model.parameters())
    train_cap = None if args.max_train_batches <= 0 else args.max_train_batches
    val_cap = None if args.max_val_batches <= 0 else args.max_val_batches
    est_batches_per_epoch = (train_cap or len(train_loader)) + (val_cap or len(val_loader))
    log(
        f"Trening: train={len(train_ds)}, val={len(val_ds)}, "
        f"batch={args.batch_size}, epoki={args.epochs}, "
        f"max_batchy/ep={train_cap or 'all'}+{val_cap or 'all'}, "
        f"params={n_params:,}, out={run_dir}"
    )
    log(
        f"Szacunek CPU: ~{est_batches_per_epoch} batchy/epoka × {args.epochs} epok "
        f"(early stop patience={args.patience})"
    )

    best_val = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    best_path = run_dir / "best.pt"

    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(
            model,
            train_loader,
            optimizer,
            device,
            ema_momentum=args.ema_momentum,
            grad_clip=args.grad_clip,
            train=True,
            epoch=epoch,
            total_epochs=args.epochs,
            phase="train",
            log_every_sec=args.log_every_sec,
            log_every_batches=args.log_every_batches,
            max_batches=train_cap,
        )
        val_loss = run_epoch(
            model,
            val_loader,
            optimizer,
            device,
            ema_momentum=args.ema_momentum,
            grad_clip=0.0,
            train=False,
            epoch=epoch,
            total_epochs=args.epochs,
            phase="val",
            log_every_sec=args.log_every_sec,
            log_every_batches=args.log_every_batches,
            max_batches=val_cap,
        )
        row = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss}
        history.append(row)
        improved = val_loss < best_val - args.min_delta
        if improved:
            best_val = val_loss
            best_epoch = epoch
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        log(
            f"=== epoka {epoch}/{args.epochs}  "
            f"train={train_loss:.6f}  val={val_loss:.6f}  "
            f"best_val={best_val:.6f}@ep{best_epoch}  "
            f"bez_poprawy={epochs_without_improvement}/{args.patience or '∞'} ==="
        )

        ckpt = {
            "epoch": epoch,
            "best_epoch": best_epoch,
            "best_val": best_val,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "args": vars(args),
            "history": history,
        }
        torch.save(ckpt, run_dir / "last.pt")
        if improved:
            torch.save(ckpt, best_path)

        if scheduler is not None:
            scheduler.step()

        if args.patience > 0 and epochs_without_improvement >= args.patience:
            log(
                f"Early stopping: brak poprawy val przez {args.patience} epok "
                f"(min_delta={args.min_delta}). Najlepszy: ep {best_epoch}, val={best_val:.6f}"
            )
            break

    with open(run_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    log(f"Zapisano historię -> {run_dir / 'history.json'}")
    log(f"OK: best val={best_val:.6f} (ep {best_epoch}) -> {best_path}")

    if args.pin is not None:
        args.pin.parent.mkdir(parents=True, exist_ok=True)
        try:
            rel = best_path.relative_to(ROOT)
        except ValueError:
            rel = best_path
        args.pin.write_text(str(rel).replace("\\", "/") + "\n", encoding="utf-8")
        log(f"Pin checkpointu -> {args.pin}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
