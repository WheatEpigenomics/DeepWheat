
#!/usr/bin/env python3
"""Predict DeepEXP log1p(TPM) and write integrated-gradient CSVs and PDFs.

Prepare one fixed scaler per organ from raw reference features:
  python deepwheat_predict_ig.py fit-scaler --epi ref/spike.epi.tsv \
      --genes ref/spike.genes.txt --out scalers/spike.scaler.npz
For published weights use the original run's merged seq/epi/TPM gene list.
For newly trained weights use the exact training IDs used to fit its scaler.
The reference TSV must retain the training track order. The scaler records it.

Predict with the original command-line arguments plus --scaler_dir scalers.
Alternatively, for the original measurements only, pass --h5_dir original.
That directory holds <prefix>.epi.h5 (normalized dataset_1, before cropping)
and <prefix>.genes.txt (one ID per HDF5 row, in its original order).
The training filenames <prefix>_epi.h5 and <prefix>_gene_list.txt also work.
In HDF5 mode --epi_dir supplies the original <prefix>.epi.tsv track header.
Seed inputs may use the shorter prefixes e5.seed, e7.seed and e9.seed.
Outputs always use the canonical prefixes 5-DAP-seed, 7-DAP-seed and 9-DAP-seed.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np


PREFIXES = ("spike", "leaf", "vl", "5-DAP-seed", "7-DAP-seed", "9-DAP-seed")
SEED_ALIASES = {"5-DAP-seed": "e5.seed", "7-DAP-seed": "e7.seed", "9-DAP-seed": "e9.seed"}
TRACK_LENGTH = 10000
N_TRACKS = 5
SEQ_IDX = np.r_[1000:4500, 7500:8200]
EPI_IDX = np.concatenate([SEQ_IDX + i * TRACK_LENGTH for i in range(N_TRACKS)])
BASES = np.zeros((256, 4), dtype=np.float32)
BASES[np.frombuffer(b"ACGT", dtype=np.uint8)] = np.eye(4, dtype=np.float32)
csv.field_size_limit(2**30)


def input_prefixes(prefix):
    return (prefix, SEED_ALIASES[prefix]) if prefix in SEED_ALIASES else (prefix,)


def organ_file(directory, prefix, *suffixes):
    for name in input_prefixes(prefix):
        for suffix in suffixes:
            path = directory / (name + suffix)
            if path.is_file():
                return path
    return directory / (prefix + suffixes[0])


def read_ids(path):
    with Path(path).open(encoding="utf-8-sig") as source:
        return [line for raw in source if (line := raw.strip()) and not line.startswith("#")]


def track_names(header):
    names = [name for name in header if name != "gene_id"]
    if (header.count("gene_id") != 1 or len(names) != N_TRACKS
            or len(set(names)) != N_TRACKS or any(not name for name in names)):
        raise ValueError("Expected gene_id and five uniquely named epigenomic tracks")
    return names


def epi_header(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return track_names(next(csv.reader(source, delimiter="\t"), []))


def epi_rows(path, requested, tracks):
    """Read only matching genes, retaining training track and position order."""
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source, delimiter="\t")
        header = next(reader, [])
        if set(track_names(header)) != set(tracks):
            raise ValueError(f"{path}: tracks differ from scaler tracks {tracks}")
        gene_col = header.index("gene_id")
        columns = [header.index(track) for track in tracks]
        for row in reader:
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError(f"{path}:{reader.line_num}: wrong number of columns")
            gene = row[gene_col]
            if gene not in requested:
                continue
            if gene in seen:
                raise ValueError(f"{path}: duplicate gene {gene}")
            seen.add(gene)
            pieces = []
            for track, col in zip(tracks, columns):
                values = np.asarray(row[col].split(","), dtype=np.float32)
                if values.size != TRACK_LENGTH:
                    raise ValueError(f"{path}: {gene}/{track} has {values.size} values, expected {TRACK_LENGTH}")
                pieces.append(values[SEQ_IDX])
            features = np.concatenate(pieces)
            if not np.isfinite(features).all():
                raise ValueError(f"{path}: non-finite epigenomic signal for {gene}")
            yield gene, features
    missing = requested - seen
    if missing:
        raise ValueError(f"{path}: missing {len(missing)} genes, e.g. {sorted(missing)[:5]}")


def fit_scaler(argv):
    parser = argparse.ArgumentParser(description="Export fixed per-position MinMax parameters for one organ.")
    parser.add_argument("--epi", type=Path, required=True, help="Original unscaled TSV, in training track order")
    parser.add_argument("--genes", type=Path, required=True, help="Exact reference gene IDs, one per line, no header")
    parser.add_argument("--out", type=Path, required=True, help="Output <prefix>.scaler.npz")
    args = parser.parse_args(argv)
    from sklearn.preprocessing import MinMaxScaler

    genes = set(read_ids(args.genes))
    if not genes:
        parser.error("The reference gene list is empty")
    tracks = epi_header(args.epi)
    scaler = MinMaxScaler()
    batch = []
    # MinMaxScaler acts on each column independently. Fitting the retained
    # 21,000 columns gives the same parameters as fitting all 50,000 then cropping.
    for _, values in epi_rows(args.epi, genes, tracks):
        batch.append(values)
        if len(batch) == 64:
            scaler.partial_fit(np.stack(batch))
            batch.clear()
    if batch:
        scaler.partial_fit(np.stack(batch))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.out.parent, delete=False) as tmp:
        temp_path = Path(tmp.name)
    try:
        with temp_path.open("wb") as dest:
            np.savez_compressed(dest, tracks=np.asarray(tracks), positions=SEQ_IDX,
                                scale=scaler.scale_, offset=scaler.min_,
                                n_reference=np.int64(scaler.n_samples_seen_))
        temp_path.replace(args.out)
    finally:
        if temp_path.exists():
            temp_path.unlink()
    print(f"Saved {args.out} ({len(genes)} reference genes; tracks {', '.join(tracks)})")


def load_epi(path, order, scaler_path):
    with np.load(scaler_path, allow_pickle=False) as saved:
        tracks = saved["tracks"].tolist()
        scale, offset = saved["scale"], saved["offset"]
        if (len(tracks) != N_TRACKS or len(set(tracks)) != N_TRACKS
                or not np.array_equal(saved["positions"], SEQ_IDX)
                or scale.shape != EPI_IDX.shape or offset.shape != EPI_IDX.shape
                or not np.isfinite(scale).all() or not np.isfinite(offset).all()):
            raise ValueError(f"{scaler_path}: incompatible track layout or scaling parameters")
    index = {gene: i for i, gene in enumerate(order)}
    result = np.empty((len(order), len(EPI_IDX)), dtype=np.float32)
    for gene, raw in epi_rows(path, set(index), tracks):
        # This is sklearn's fitted transform, including its constant-column handling.
        result[index[gene]] = raw * scale + offset
    return result, tracks


def load_training_epi(h5_dir, prefix, order, epi_path):
    import h5py

    tracks = epi_header(epi_path)
    pairs = [(h5_dir / (name + matrix), h5_dir / (name + ids))
             for name in input_prefixes(prefix)
             for matrix, ids in ((".epi.h5", ".genes.txt"), ("_epi.h5", "_gene_list.txt"))]
    for matrix_path, ids_path in pairs:
        if matrix_path.is_file() and ids_path.is_file():
            break
    else:
        raise FileNotFoundError(f"{h5_dir}: missing a matching normalized HDF5 and gene list for {prefix}")
    genes = read_ids(ids_path)
    index = {gene: i for i, gene in enumerate(genes)}
    if len(index) != len(genes):
        raise ValueError(f"{prefix}: duplicate IDs in the HDF5 gene list")
    missing = set(order) - index.keys()
    if missing:
        raise ValueError(f"{prefix}: missing HDF5 genes, e.g. {sorted(missing)[:5]}")
    result = np.empty((len(order), len(EPI_IDX)), dtype=np.float32)
    with h5py.File(matrix_path, "r") as source:
        data = source["dataset_1"]
        if data.shape != (len(genes), N_TRACKS * TRACK_LENGTH):
            raise ValueError(f"{prefix}: HDF5 shape {data.shape} does not match the original layout")
        # h5py requires sorted, distinct row indices for fancy indexing.
        rows = sorted((index[gene], target) for target, gene in enumerate(order))
        for start in range(0, len(rows), 64):
            h5_rows, targets = zip(*rows[start:start + 64])
            result[list(targets)] = data[list(h5_rows), :][:, EPI_IDX]
    if not np.isfinite(result).all():
        raise ValueError(f"{prefix}: non-finite values in normalized HDF5 input")
    return result, tracks


def load_seq(path, requested):
    order, sequences, seen = [], [], set()
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source, delimiter="\t")
        if not {"gene_id", "sequence"}.issubset(reader.fieldnames or ()):
            raise ValueError(f"{path}: expected gene_id and sequence columns")
        for row in reader:
            gene = row["gene_id"]
            if gene not in requested:
                continue
            seq = row["sequence"].upper()
            if gene in seen or len(seq) != TRACK_LENGTH:
                raise ValueError(f"{path}: duplicate gene or wrong sequence length for {gene}")
            seen.add(gene)
            order.append(gene)
            codes = np.frombuffer(seq.encode("ascii"), dtype=np.uint8)
            sequences.append(BASES[codes[SEQ_IDX]])
    missing = requested - seen
    if missing:
        raise ValueError(f"{path}: missing sequence for {sorted(missing)[:5]}")
    return order, np.stack(sequences)[..., np.newaxis]


def integrated_gradients(model, seq, epi, steps):
    """Original IG convention: zero baseline, mean of gradients including endpoints."""
    import tensorflow as tf

    seq = tf.convert_to_tensor(seq, tf.float32)
    epi = tf.convert_to_tensor(epi, tf.float32)
    g_seq, g_epi = tf.zeros_like(seq), tf.zeros_like(epi)
    for alpha in np.linspace(0, 1, steps, dtype=np.float32):
        x_seq, x_epi = alpha * seq, alpha * epi
        with tf.GradientTape() as tape:
            tape.watch([x_epi, x_seq])
            output = model([x_epi, x_seq], training=False)
        grad_epi, grad_seq = tape.gradient(output, [x_epi, x_seq])
        g_seq += grad_seq
        g_epi += grad_epi
    attr_seq = ((g_seq / steps) * seq).numpy()[0, :, :, 0]
    attr_epi = ((g_epi / steps) * epi).numpy()[0].reshape(N_TRACKS, len(SEQ_IDX))
    return attr_seq.sum(axis=1), attr_epi


def save_ig(out_dir, gene, seq, epi, tracks):
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pd.DataFrame({"position": np.arange(len(seq)), "attribution": seq}).to_csv(
        out_dir / f"{gene}_seq_attr.csv", index=False)
    pd.DataFrame(epi, index=tracks).to_csv(out_dir / f"{gene}_epi_attr.csv")
    full = (0, len(seq))
    windows = [full] + [(i, min(i + 200, len(seq))) for i in range(0, len(seq), 200)]
    for start, end in windows:
        suffix = "" if (start, end) == full else f"_{start}_{end}"
        title = "" if not suffix else f" ({start}-{end})"
        fig, (ax_seq, ax_epi) = plt.subplots(2, 1, figsize=(12, 4),
                                             gridspec_kw={"height_ratios": [1, 2]})
        try:
            ax_seq.plot(np.arange(start, end), seq[start:end], lw=0.6)
            ax_seq.set_xlim(start - 0.5, end - 0.5)
            ax_seq.set_title(f"{gene} Seq IG{title}")
            block = epi[:, start:end]
            limit = float(np.max(np.abs(block))) or 1.0
            im = ax_epi.imshow(block, aspect="auto", interpolation="nearest", cmap="coolwarm",
                               vmin=-limit, vmax=limit,
                               extent=(start - 0.5, end - 0.5, len(tracks) - 0.5, -0.5))
            ax_epi.set_yticks(np.arange(len(tracks)))
            ax_epi.set_yticklabels(tracks)
            ax_epi.set_title(f"Epi IG{title}")
            fig.colorbar(im, ax=ax_epi)
            fig.tight_layout()
            fig.savefig(out_dir / f"{gene}{suffix}.pdf", dpi=300)
        finally:
            plt.close(fig)


def predict(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("seq", "epi_dir", "predict_list", "attrib_list", "model_dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--scaler_dir", type=Path, help="Directory of <prefix>.scaler.npz files")
    mode.add_argument("--h5_dir", type=Path, help="Original normalized <prefix>.epi.h5 and aligned <prefix>.genes.txt")
    parser.add_argument("--tpm_dir", type=Path)
    parser.add_argument("--out_pred", type=Path, default=Path("pred_results"))
    parser.add_argument("--out_ig", type=Path, default=Path("IG_results"))
    parser.add_argument("--ig_steps", type=int, default=50, help="IG path sample count (default: 50)")
    args = parser.parse_args(argv)
    if args.ig_steps < 2:
        parser.error("--ig_steps must be at least 2 to include both endpoints")
    attrs = set(read_ids(args.attrib_list))
    requested = set(read_ids(args.predict_list)) | attrs
    if not requested:
        parser.error("Both gene lists are empty")
    order, seq = load_seq(args.seq, requested)
    import pandas as pd
    import tensorflow as tf

    for gpu in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as exc:
            print(f"GPU configuration: {exc}", file=sys.stderr)

    args.out_pred.mkdir(parents=True, exist_ok=True)
    done = []
    for prefix in PREFIXES:
        model_path = organ_file(args.model_dir, prefix, ".h5", "_full_model.h5")
        epi_path = organ_file(args.epi_dir, prefix, ".epi.tsv")
        if not model_path.is_file() or not epi_path.is_file():
            print(f"Skipping {prefix}: model or epigenomic TSV missing", file=sys.stderr)
            continue
        if args.scaler_dir is not None:
            epi, tracks = load_epi(epi_path, order, organ_file(args.scaler_dir, prefix, ".scaler.npz"))
        else:
            epi, tracks = load_training_epi(args.h5_dir, prefix, order, epi_path)
        model = tf.keras.models.load_model(str(model_path), compile=False)
        logp = model.predict([epi, seq], batch_size=256, verbose=0).reshape(-1)
        df = pd.DataFrame({"gene_id": order, "Pred_log1p": logp})
        if args.tpm_dir is not None:
            tpm_path = organ_file(args.tpm_dir, prefix, ".tpm")
            if tpm_path.is_file():
                measured = pd.read_csv(tpm_path, sep="\t", header=None,
                                       names=["gene_id", "True_TPM"], dtype={"gene_id": str})
                df = df.merge(measured, on="gene_id", how="left", validate="many_to_one")
        df.to_csv(args.out_pred / f"{prefix}_pred.csv", index=False)
        if attrs:
            ig_dir = args.out_ig / prefix
            ig_dir.mkdir(parents=True, exist_ok=True)
            for i, gene in enumerate(order):
                if gene in attrs:
                    scores, matrix = integrated_gradients(model, seq[i:i+1], epi[i:i+1], args.ig_steps)
                    save_ig(ig_dir, gene, scores, matrix, tracks)
        done.append(prefix)
        tf.keras.backend.clear_session()
    if not done:
        parser.error("No matching organ model and epigenomic TSV found")
    print(f"Finished {', '.join(done)} for {len(order)} genes")


if __name__ == "__main__":
    if sys.argv[1:2] == ["fit-scaler"]:
        fit_scaler(sys.argv[2:])
    else:
        predict(sys.argv[1:])
