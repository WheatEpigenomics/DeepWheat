#!/usr/bin/env python3


import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from contextlib import ExitStack
import csv
from dataclasses import dataclass
from functools import lru_cache
import gzip
import hashlib
from itertools import accumulate, islice
import json
import logging
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import h5py
import numpy as np


RADII = (3000, 2000)
FULL_LENGTH = 2 * sum(RADII)
TRACKS = ("ATAC", "K27ac", "K27", "K36", "K4")
FLANK_KEYS = ("tss_up", "tss_down", "tts_up", "tts_down")
DNA_ALPHABET = frozenset("ACGTRYMKWSBDHVN")
VCF_BASES = frozenset("ACGT")
COMPLEMENT = str.maketrans("ACGTRYMKWSBDHVN", "TGCAYRKMWSVHDBN")
ONE_HOT = np.zeros((256, 4), dtype=np.float32)
for channel, base in enumerate(b"ACGT"):
    ONE_HOT[base, channel] = 1
FIELDS = ("chrom", "pos", "gene_id", "strand", "ref", "alt", "tissue",
          "log1p_ref", "log1p_alt", "delta_log1p", "TPM_ref", "TPM_alt",
          "delta_TPM", "status", "detail")


def open_input(path, mode="rt"):
    opener = gzip.open if path.suffix.lower() in {".gz", ".bgz", ".bgzf"} else open
    return opener(path, mode)


def reverse_complement(seq):
    return seq.translate(COMPLEMENT)[::-1]


class Unscorable(Exception):
    """A single allele or allele/gene pair cannot be scored."""

    def __init__(self, status, detail):
        super().__init__(detail)
        self.status = status


@dataclass(frozen=True)
class Gene:
    name: str
    chrom: str
    strand: str
    anchors: tuple  # annotated GFF3 nucleotides, converted to zero-based positions
    cut_offset: int

    @property
    def cuts(self):
        return tuple(anchor + self.cut_offset for anchor in self.anchors)


@dataclass(frozen=True)
class Window:
    cut: int
    up: int
    down: int
    strand: str
    anchor: int

    def bounds(self, shift=0):
        cut = self.cut + shift
        if self.strand == "+":
            return cut - self.up, cut + self.down
        return cut - self.down, cut + self.up

    def orient(self, sequence):
        return sequence if self.strand == "+" else reverse_complement(sequence)


def read_genes(path, mode):
    genes = {}
    with open_input(path) as source:
        for line_no, line in enumerate(source, 1):
            if line.rstrip() == "##FASTA":
                break
            if line.startswith("#") or not line.strip():
                continue
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) != 9:
                raise ValueError(f"{path}:{line_no}: expected nine GFF3 columns")
            chrom, _, kind, first, last, _, strand, _, attrs = fields
            if kind != "gene":
                continue
            attrs = dict(item.strip().split("=", 1) for item in attrs.split(";") if "=" in item)
            name = attrs.get("ID", "")
            if name.startswith("gene:"):
                name = name[5:]
            if not name:
                continue
            start, end = int(first), int(last)
            if strand not in ("+", "-") or start < 1 or end < start or name in genes:
                raise ValueError(f"{path}:{line_no}: invalid strand, interval, or duplicate gene {name!r}")
            anchors = (start - 1, end - 1) if strand == "+" else (end - 1, start - 1)
            # get_seq.py places its cut just after the GFF nucleotide on both
            # strands. gff-base puts offset zero on the annotated base instead.
            cut_offset = int(mode == "deepwheat" or strand == "-")
            genes[name] = Gene(name, chrom, strand, anchors, cut_offset)
    if not genes:
        raise ValueError(f"{path}: no named genes")
    return genes


class GeneIndex:
    """Find candidate genes without scanning the entire GFF for each allele."""

    def __init__(self, genes):
        by_chrom = defaultdict(list)
        for gene in genes:
            for cut, radius in zip(gene.cuts, RADII):
                by_chrom[gene.chrom].append((cut - radius, cut + radius, gene.name))
        self.chromosomes = {}
        for chrom, intervals in by_chrom.items():
            intervals.sort()
            starts = [start for start, _, _ in intervals]
            max_ends = list(accumulate((end for _, end, _ in intervals), max))
            self.chromosomes[chrom] = (starts, max_ends, intervals)

    def find(self, chrom, left, right):
        starts, max_ends, intervals = self.chromosomes[chrom]
        # Include touching boundaries for an insertion between two nucleotides.
        first, stop = bisect_left(max_ends, left), bisect_right(starts, right)
        return sorted({gene for _, end, gene in intervals[first:stop] if end >= left})


@dataclass(frozen=True)
class Allele:
    chrom: str
    pos: int
    ref: str
    alt: str

    @property
    def start(self):
        return self.pos - 1

    @property
    def stop(self):
        return self.start + len(self.ref)


def read_vcf(path):
    with open_input(path) as source:
        for line_no, line in enumerate(source, 1):
            if line.startswith("#") or not line.strip():
                continue
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) < 5:
                raise ValueError(f"{path}:{line_no}: expected CHROM, POS, ID, REF and ALT")
            chrom, pos, _, ref, alternatives = fields[:5]
            try:
                pos = int(pos)
            except ValueError as exc:
                raise ValueError(f"{path}:{line_no}: invalid VCF POS {pos!r}") from exc
            for alt in alternatives.split(","):
                yield Allele(chrom, pos, ref.upper(), alt)


@dataclass(frozen=True)
class Edit:
    start: int
    stop: int
    alt: str

    @classmethod
    def from_allele(cls, allele):
        # Strip shared VCF padding after retaining the original REF for validation.
        ref, alt = allele.ref, allele.alt.upper()
        left, common = 0, min(len(ref), len(alt))
        while left < common and ref[left] == alt[left]:
            left += 1
        r, a = len(ref), len(alt)
        while r > left and a > left and ref[r - 1] == alt[a - 1]:
            r -= 1
            a -= 1
        return cls(allele.start + left, allele.start + r, alt[left:a])

    @property
    def delta(self):
        return len(self.alt) - (self.stop - self.start)

    def touches(self, window):
        left, right = window.bounds()
        if self.start == self.stop:  # insertion at a boundary
            return left <= self.start <= right
        return (self.start < right and self.stop > left) or (
            self.delta != 0 and self.start <= window.anchor < self.stop)

    def alternate_window(self, window, fetch):
        # Lift the annotated GFF nucleotide first, then apply the same slice
        # convention used for REF. This matters for an insertion next to a TSS.
        if self.delta and self.start <= window.anchor < self.stop:
            raise Unscorable("anchor_disrupted", "Length-changing edit replaces the window anchor")
        shift = self.delta if window.anchor >= self.stop else 0
        left, right = window.bounds(shift)
        alt_end = self.start + len(self.alt)
        pieces = []
        if left < self.start:
            pieces.append(fetch(left, min(right, self.start)))
        a, b = max(left, self.start), min(right, alt_end)
        if a < b:
            pieces.append(self.alt[a - self.start:b - self.start])
        if right > alt_end:
            pieces.append(fetch(max(left, alt_end) - self.delta, right - self.delta))
        return window.orient("".join(pieces))


def fasta_window(genome, chrom, left, right):
    """Match get_seq.py padding at actual chromosome ends."""
    if chrom not in genome:
        raise Unscorable("missing_chromosome", f"{chrom} is absent from the FASTA")
    record = genome[chrom]
    n = len(record)
    start, stop = max(left, 0), min(right, n)
    middle = record[start:stop] if start < stop else ""
    left_pad = max(0, min(right, 0) - left)
    right_pad = max(0, right - max(left, n))
    return "N" * left_pad + middle + "N" * right_pad


class SequenceTable:
    """Index the original sequence TSV by row offset, keeping DNA off the heap."""

    def __init__(self, stream):
        self.stream = stream
        self.offsets = {}
        header = stream.readline().rstrip(b"\r\n").lower().split(b"\t")
        if len(header) != 2 or header[0] not in (b"gene_id", b"gene"):
            raise ValueError("Expected a two-column gene_id/sequence TSV with a header")
        while True:
            offset = stream.tell()
            line = stream.readline()
            if not line:
                break
            if not line.strip():
                continue
            name, separator, _ = line.partition(b"\t")
            gene = name.decode()
            if not separator or gene in self.offsets:
                raise ValueError(f"Invalid or duplicate sequence row for {gene!r}")
            self.offsets[gene] = offset

    def get(self, name):
        if name not in self.offsets:
            raise Unscorable("missing_sequence", f"{name} is absent from the sequence TSV")
        self.stream.seek(self.offsets[name])
        _, seq = self.stream.readline().rstrip(b"\r\n").split(b"\t", 1)
        seq = seq.decode("ascii").upper()
        if len(seq) != FULL_LENGTH or not set(seq) <= DNA_ALPHABET:
            raise ValueError(f"{name}: expected {FULL_LENGTH} IUPAC DNA bases in the sequence TSV")
        return seq


class GeneDNA:
    """Independent TSS and TTS windows, with genomic-forward reference buffers."""

    def __init__(self, gene, flanks, genome, seq_table):
        self.chrom = gene.chrom
        self.genome = genome
        self.buffers = []
        self.windows = []
        full = seq_table.get(gene.name) if seq_table is not None else None
        offset = 0
        for cut, radius, (up, down) in zip(gene.cuts, RADII, (flanks[:2], flanks[2:])):
            left, right = cut - radius, cut + radius
            if full is None:
                bases = fasta_window(genome, gene.chrom, left, right)
            else:
                bases = full[offset:offset + 2 * radius]
                if gene.strand == "-":
                    bases = reverse_complement(bases)
                if genome is not None and bases != fasta_window(genome, gene.chrom, left, right):
                    raise ValueError(f"{gene.name}: sequence TSV and FASTA disagree. Check coordinates/build.")
            self.buffers.append((left, right, bases))
            if up or down:
                self.windows.append(Window(cut, up, down, gene.strand, cut - gene.cut_offset))
            offset += 2 * radius
        self.buffers.sort()
        (a, b, first), (c, d, second) = self.buffers
        overlap = min(b, d) - c
        if overlap > 0 and first[c-a:c-a+overlap] != second[:overlap]:
            raise ValueError(f"{gene.name}: overlapping TSS/TTS sequences disagree")
        self.ref_parts = [w.orient(self.fetch(*w.bounds())) for w in self.windows]
        self.ref = "".join(self.ref_parts)

    def fetch(self, left, right):
        """Fetch exact reference bases, including across overlapping TSV buffers."""
        cursor, parts = left, []
        for start, end, seq in self.buffers:
            if start <= cursor < end:
                stop = min(end, right)
                parts.append(seq[cursor-start:stop-start])
                cursor = stop
                if cursor == right:
                    return "".join(parts)
        if self.genome is not None:
            return fasta_window(self.genome, self.chrom, left, right)
        raise Unscorable("needs_fasta", "Reference span extends beyond stored TSV windows. Supply --fasta.")

    def alternate(self, allele, edit):
        hits = [edit.touches(w) for w in self.windows]
        if not any(hits):
            raise Unscorable("outside_model_window", "Edit falls outside the windows used by this model")
        if self.fetch(allele.start, allele.stop) != allele.ref:
            raise Unscorable("ref_mismatch", "VCF REF differs from the genomic-forward reference")
        parts = []
        for hit, window, ref in zip(hits, self.windows, self.ref_parts):
            if hit:
                parts.append(edit.alternate_window(window, self.fetch))
            else:
                parts.append(ref)
        alt = "".join(parts)
        if len(alt) != len(self.ref):
            raise RuntimeError("Internal error: alternate and reference window lengths differ")
        return alt


def h5_text(attrs, name):
    value = attrs.get(name)
    return value.decode() if isinstance(value, bytes) else value


def h5_coordinate_mode(attrs):
    mode = h5_text(attrs, "coordinate_mode")
    if mode is None and "GFF integer centers" in (h5_text(attrs, "coordinate_convention") or ""):
        return "deepwheat"
    return mode


def agree(requested, recorded, field):
    if requested is not None and recorded is not None and requested != recorded:
        raise ValueError(f"{field}: supplied {requested!r}, recorded {recorded!r}")
    return recorded if requested is None else requested


def read_settings(args):
    path = args.settings or args.model.parent / "run_settings.json"
    if not path.is_file() and args.settings is None:
        return {}, path.parent
    with path.open() as stream:
        return json.load(stream), path.parent


def profile(args, settings, attrs):
    inputs = settings.get("inputs", {})
    saved = inputs.get("flanks")
    saved_flanks = tuple(saved[k] for k in FLANK_KEYS) if saved is not None else None
    flanks = agree(tuple(args.flanks) if args.flanks else None, saved_flanks, "flanks")
    recorded_scale = inputs.get("scale")
    if recorded_scale == "log1p(TPM)":
        recorded_scale = "log1pTPM"
    recorded_scale = agree(settings.get("label_scale"), recorded_scale, "training label scale")
    scale = agree(args.label_scale, recorded_scale, "label scale")
    if flanks is None or scale not in ("TPM", "log1pTPM"):
        raise ValueError("Supply run_settings.json or set both --flanks and --label-scale. "
                         "The published log model uses --flanks 2000 1500 500 200 --label-scale log1pTPM.")
    if not any(flanks) or any(type(n) is not int or n < 0 or n > r
                              for n, r in zip(flanks, (3000, 3000, 2000, 2000))):
        raise ValueError(f"Invalid TSS/TTS flank lengths: {flanks}")
    coord = agree(inputs.get("coordinate_mode"), h5_coordinate_mode(attrs), "training coordinate mode")
    coord = agree(args.coordinate_mode, coord, "coordinate mode") or "deepwheat"
    if coord not in ("deepwheat", "gff-base"):
        raise ValueError(f"Unknown coordinate mode {coord!r}")
    tissue_names = [t for t in (args.tissue, settings.get("tissue"), h5_text(attrs, "tissue")) if t]
    if len({t.casefold() for t in tissue_names}) > 1:
        raise ValueError(f"Tissue differs between arguments, model and HDF5: {tissue_names}")
    tissue = tissue_names[0] if tissue_names else args.model.stem
    recorded_tracks = h5_text(attrs, "track_order")
    if recorded_tracks is not None and tuple(recorded_tracks.split(",")) != TRACKS:
        raise ValueError(f"Unexpected HDF5 track order: {recorded_tracks}")
    if tuple(inputs.get("track_order", TRACKS)) != TRACKS:
        raise ValueError("Training track order differs from the DeepEXP five-track layout")
    agree(inputs.get("epi_layout"), h5_text(attrs, "epi_layout"), "epigenome layout")
    return flanks, scale, coord, tissue


def feature_indices(flanks):
    spans = []
    offset = 0
    for radius, (up, down) in zip(RADII, (flanks[:2], flanks[2:])):
        if up or down:
            spans.append((offset + radius - up, offset + radius + down))
        offset += 2 * radius
    epi = np.concatenate([np.arange(track * FULL_LENGTH + start, track * FULL_LENGTH + end)
                          for track in range(len(TRACKS)) for start, end in spans])
    return spans, epi


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check_gene_labels(h5, names, gene_file, gene_hash):
    """Check all available row labels against the gene list used for indexing."""
    embedded = "gene_ids" in h5
    if embedded and list(h5["gene_ids"].asstr()[:]) != names:
        raise ValueError(f"Gene order differs from IDs embedded in {h5.filename}")
    if gene_hash:
        canonical = hashlib.sha256(("\n".join(names) + "\n").encode()).hexdigest()
        if canonical != gene_hash and file_sha256(gene_file) != gene_hash:
            raise ValueError(f"Gene-list SHA-256 differs from the row order recorded in {h5.filename}")
    return embedded or bool(gene_hash)


def gene_rows(h5, gene_file, epi_file, inputs, allow_unverified):
    ds = h5["dataset_1"]
    if ds.ndim != 2 or ds.shape[1] != len(TRACKS) * FULL_LENGTH:
        raise ValueError(f"Expected a gene-by-50000 epigenomic matrix, got {ds.shape}")
    with open_input(gene_file) as source:
        names = [line.strip() for line in source if line.strip()]
    if len(names) == ds.shape[0] + 1 and names[0].lower() == "gene_id":
        names = names[1:]
    rows = {name: i for i, name in enumerate(names)}
    if len(names) != ds.shape[0] or len(rows) != len(names):
        raise ValueError("Gene list has a different row count from the HDF5 or contains duplicate IDs")
    gene_hash = h5_text(h5.attrs, "genes_sha256")
    if gene_hash is None and "gene_ids" not in h5:
        hashes = inputs.get("sha256", {})
        if hashes.get("epi") and hashes.get("genes"):
            if file_sha256(epi_file) != hashes["epi"]:
                raise ValueError("Legacy HDF5 has no embedded gene IDs and differs from the training matrix")
            gene_hash = hashes["genes"]
    if check_gene_labels(h5, names, gene_file, gene_hash):
        return rows
    if allow_unverified:
        logging.warning("Legacy HDF5 has no row IDs or checksum. Row identity relies on its paired --gene-list.")
    else:
        raise ValueError("Cannot verify legacy HDF5 gene order. Supply the training file hashes in --settings "
                         "or use --allow-unverified-gene-order with the original companion gene list.")
    return rows


def paired_epi_dataset(alt_h5, ref_h5, rows, gene_file, coord, tissue, layout):
    """ALT has its own values but the same gene rows and feature columns as REF."""
    data = alt_h5["dataset_1"]
    if data.shape != ref_h5["dataset_1"].shape:
        raise ValueError(f"ALT matrix shape {data.shape} differs from REF {ref_h5['dataset_1'].shape}")
    attrs = alt_h5.attrs
    agree(h5_text(attrs, "track_order"), ",".join(TRACKS), "ALT track order")
    agree(h5_coordinate_mode(attrs), coord, "ALT coordinate mode")
    agree(h5_text(attrs, "epi_layout"), layout, "ALT epigenome layout")
    alt_tissue = h5_text(attrs, "tissue")
    if tissue and alt_tissue and tissue.casefold() != alt_tissue.casefold():
        raise ValueError(f"ALT tissue {alt_tissue!r} differs from REF tissue {tissue!r}")
    if not check_gene_labels(alt_h5, list(rows), gene_file, h5_text(attrs, "genes_sha256")):
        logging.info("ALT matrix has no embedded gene labels. Using the shared REF gene-list order.")
    return data


def input_path(supplied, recorded, settings_dir, flag):
    if supplied is not None:
        return supplied
    if recorded:
        return settings_dir / recorded
    raise ValueError(f"Supply {flag} or a training settings file containing its path")


def candidate_rows(vcf, genes, index, tissue, rows, get_dna, genome):
    """Emit each allele/gene pair once, with both window copies edited together."""
    for allele in read_vcf(vcf):
        row = dict(chrom=allele.chrom, pos=allele.pos, ref=allele.ref, alt=allele.alt, tissue=tissue)
        alt = allele.alt.upper()
        if not allele.ref or not alt or not set(allele.ref + alt) <= VCF_BASES:
            yield dict(row, status="unsupported_allele", detail="Expected explicit A/C/G/T REF and ALT"), None, None
            continue
        if allele.pos < 1:
            yield dict(row, status="invalid_position", detail="POS must name a reference base"), None, None
            continue
        if allele.ref == alt:
            yield dict(row, status="no_change", detail="REF equals ALT"), None, None
            continue
        if allele.chrom not in index.chromosomes:
            yield dict(row, status="missing_chromosome", detail="Chromosome absent from GFF3 genes"), None, None
            continue
        if genome is not None and (allele.chrom not in genome or allele.stop > len(genome[allele.chrom])):
            yield dict(row, status="invalid_reference_span", detail="VCF span outside FASTA"), None, None
            continue
        candidates = index.find(allele.chrom, allele.start, allele.stop)
        if not candidates:
            yield dict(row, status="outside_model_window", detail="No annotated gene window overlaps"), None, None
            continue
        edit = Edit.from_allele(allele)
        for name in candidates:
            gene = genes[name]
            record = dict(row, gene_id=name, strand=gene.strand)
            try:
                if name not in rows:
                    raise Unscorable("missing_epigenome", "Gene absent from this tissue's epigenomic matrix")
                dna = get_dna(name)
                alt_seq = dna.alternate(allele, edit)
                yield record, dna.ref, alt_seq
            except Unscorable as exc:
                yield dict(record, status=exc.status, detail=str(exc)), None, None


def epi_reader(dataset, rows, indices):
    @lru_cache(maxsize=128)
    def read(gene):
        values = np.asarray(dataset[rows[gene]], dtype=np.float32)[indices]
        if not np.isfinite(values).all():
            raise ValueError(f"{gene}: nonfinite epigenomic inputs in {dataset.file.filename}")
        return values
    return read


class Predictor:
    def __init__(self, model, length, dataset, rows, epi_indices, alt_dataset=None):
        self.model = model
        shapes = [tuple(t.shape) for t in model.inputs]
        if len(shapes) != 2 or sorted(len(s) for s in shapes) not in ([2, 3], [2, 4]):
            raise ValueError(f"Expected one epigenome input and one DNA input, got {shapes}")
        self.epi_slot = next(i for i, s in enumerate(shapes) if len(s) == 2)
        epi_shape, dna_shape = shapes[self.epi_slot], shapes[1-self.epi_slot]
        if (epi_shape[1] not in (None, len(epi_indices)) or dna_shape[1] not in (None, length)
                or dna_shape[2:] not in ((4,), (4, 1))):
            raise ValueError(f"Model input shapes {shapes} disagree with the specified {length} bp window")
        self.add_axis = len(dna_shape) == 4
        self.ref_scores = {}
        self.ref_epi = epi_reader(dataset, rows, epi_indices)
        self.alt_epi = self.ref_epi if alt_dataset is None else epi_reader(alt_dataset, rows, epi_indices)

    def predict(self, pairs, *, alternate=False):
        read_epi = self.alt_epi if alternate else self.ref_epi
        epi = np.stack([read_epi(gene) for gene, _ in pairs])
        dna = np.stack([ONE_HOT[np.frombuffer(seq.encode("ascii"), dtype=np.uint8)] for _, seq in pairs])
        if self.add_axis:
            dna = dna[..., None]
        inputs = [epi, dna] if self.epi_slot == 0 else [dna, epi]
        values = np.asarray(self.model(inputs, training=False))
        if values.shape not in ((len(pairs),), (len(pairs), 1)) or not np.isfinite(values).all():
            raise ValueError("Model must return one finite expression prediction per input pair")
        return values.reshape(-1).tolist()

    def score_batch(self, batch, scale):
        refs, alts, alt_rows = {}, [], []
        for i, (row, ref, alt) in enumerate(batch):
            if ref is None:
                continue
            gene = row["gene_id"]
            if gene not in self.ref_scores:
                refs[gene] = ref
            if alt == ref and (self.alt_epi is self.ref_epi or
                               np.array_equal(self.alt_epi(gene), self.ref_epi(gene))):
                row["status"] = "unchanged_model_input"
                continue
            row["status"] = "scored"
            alts.append((gene, alt))
            alt_rows.append(i)
        if refs:
            self.ref_scores.update(zip(refs, self.predict(list(refs.items()))))
        alt_scores = dict(zip(alt_rows, self.predict(alts, alternate=True))) if alts else {}
        for i, (row, ref, _) in enumerate(batch):
            if ref is None:
                continue
            baseline = self.ref_scores[row["gene_id"]]
            changed = alt_scores.get(i, baseline)
            if scale == "log1pTPM":
                row.update(log1p_ref=baseline, log1p_alt=changed, delta_log1p=changed-baseline)
                try:
                    baseline, changed = math.expm1(baseline), math.expm1(changed)
                except OverflowError:
                    row.update(status="tpm_overflow", detail="Log scores available. TPM exceeds float range.")
                    continue
            row.update(TPM_ref=baseline, TPM_alt=changed, delta_TPM=changed-baseline)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--vcf", required=True, type=Path)
    parser.add_argument("--gff", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--out-prefix", required=True, type=Path)
    parser.add_argument("--fasta", type=Path, help="Reference FASTA with .fai index (uses pyfaidx)")
    parser.add_argument("--seq-tsv", type=Path, help="gene_id and 10000 bp reference sequence per row")
    parser.add_argument("--epi-h5", type=Path, help="REF five-track HDF5. Defaults to the training settings.")
    parser.add_argument("--alt-epi-h5", type=Path, metavar="FILE",
                        help="ALT 表观矩阵。省略时 ALT 使用 REF 矩阵，两份矩阵格式和行列顺序相同。")
    parser.add_argument("--gene-list", type=Path, help="HDF5 row order. Defaults to the training settings.")
    parser.add_argument("--allow-unverified-gene-order", action="store_true",
                        help="Trust a legacy companion list only when HDF5 and training metadata lack row identity")
    parser.add_argument("--settings", type=Path, help="Defaults to run_settings.json beside the model")
    parser.add_argument("--flanks", type=int, nargs=4, metavar=("TSS_UP", "TSS_DOWN", "TTS_UP", "TTS_DOWN"))
    parser.add_argument("--label-scale", choices=("TPM", "log1pTPM"))
    parser.add_argument("--coordinate-mode", choices=("deepwheat", "gff-base"),
                        help="Defaults to the HDF5 convention, or deepwheat for published inputs")
    parser.add_argument("--tissue")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if not (args.seq_tsv or args.fasta) or args.batch_size < 1:
        parser.error("Supply --seq-tsv and/or --fasta, and a positive batch size")
    return args


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    settings, settings_dir = read_settings(args)
    inputs = settings.get("inputs", {})
    files = inputs.get("files", {})
    epi_file = input_path(args.epi_h5, files.get("epi") or inputs.get("epi_file"), settings_dir, "--epi-h5")
    gene_file = input_path(args.gene_list, files.get("genes"), settings_dir, "--gene-list")
    with ExitStack() as stack:
        h5 = stack.enter_context(h5py.File(epi_file, "r"))
        flanks, scale, mode, tissue = profile(args, settings, h5.attrs)
        spans, epi_indices = feature_indices(flanks)
        if "slices_0_based_half_open" in inputs and list(map(tuple, inputs["slices_0_based_half_open"])) != spans:
            raise ValueError("Training slice indices disagree with the recorded flank lengths")
        rows = gene_rows(h5, gene_file, epi_file, inputs, args.allow_unverified_gene_order)
        alt_dataset = None
        if args.alt_epi_h5 is not None and not args.alt_epi_h5.samefile(epi_file):
            alt_h5 = stack.enter_context(h5py.File(args.alt_epi_h5, "r"))
            ref_tissue = args.tissue or settings.get("tissue") or h5_text(h5.attrs, "tissue")
            layout = h5_text(h5.attrs, "epi_layout") or inputs.get("epi_layout")
            alt_dataset = paired_epi_dataset(alt_h5, h5, rows, gene_file, mode, ref_tissue, layout)
        genes = read_genes(args.gff, mode)
        index = GeneIndex(genes.values())
        genome = None
        if args.fasta:
            from pyfaidx import Fasta
            genome = stack.enter_context(Fasta(str(args.fasta), as_raw=True, sequence_always_upper=True,
                                               build_index=False, rebuild=False))
        table = SequenceTable(stack.enter_context(open_input(args.seq_tsv, "rb"))) if args.seq_tsv else None

        @lru_cache(maxsize=128)
        def dna(name):
            return GeneDNA(genes[name], flanks, genome, table)

        import tensorflow as tf
        model = tf.keras.models.load_model(str(args.model), compile=False)
        predictor = Predictor(model, sum(flanks), h5["dataset_1"], rows, epi_indices, alt_dataset)
        logging.info("%s | %s | %s | flanks %s | REF epi=%s | ALT epi=%s",
                     tissue, scale, mode, flanks, epi_file, args.alt_epi_h5 or epi_file)
        records = candidate_rows(args.vcf, genes, index, tissue, rows, dna, genome)
        output = Path(f"{args.out_prefix}_{tissue}.tsv")
        output.parent.mkdir(parents=True, exist_ok=True)
        counts = Counter()
        with TemporaryDirectory(dir=output.parent, prefix=".variant-") as work:
            staged = Path(work) / "predictions.tsv"
            with staged.open("w", newline="", encoding="utf-8") as out:
                writer = csv.DictWriter(out, fieldnames=FIELDS, delimiter="\t", lineterminator="\n")
                writer.writeheader()
                while True:
                    batch = list(islice(records, args.batch_size))
                    if not batch:
                        break
                    predictor.score_batch(batch, scale)
                    for row, _, _ in batch:
                        writer.writerow(row)
                        counts[row["status"]] += 1
            os.replace(staged, output)
        logging.info("Wrote %s. Status counts: %s", output, dict(counts))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError) as exc:
        sys.exit(f"predict_variant_effect.py: {exc}")
