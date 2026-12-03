
#!/usr/bin/env python3
"""Extract DeepWheat epigenomic input from GFF3 and bedGraph files.

Each track produces 6,000 TSS values followed by 4,000 TTS values per gene.
Both windows follow the direction of transcription. Track columns follow the
order supplied with -p. Plain text and gzip-compressed inputs are supported.

The default coordinate mode, deepwheat, matches the published get_seq.py.
In gff-base mode, offset zero is the annotated nucleotide on either strand.
Use the same coordinate mode for the paired DNA input.
"""

import argparse
from array import array
from bisect import bisect_left, bisect_right
import gzip
from itertools import accumulate
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from typing import NamedTuple


TSS_RADIUS = 3000
TTS_RADIUS = 2000
GZIP_SUFFIXES = {".gz", ".bgz", ".bgzf"}


class Gene(NamedTuple):
    chrom: str
    strand: str
    tss: int  # 1-based GFF3 nucleotide
    tts: int  # 1-based GFF3 nucleotide
    gene_id: str


def open_text(path):
    if path.suffix.lower() in GZIP_SUFFIXES:
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open(encoding="utf-8")


def parse_gff3(path):
    genes = []
    seen_ids = set()
    missing_ids = 0
    with open_text(path) as source:
        for line_no, line in enumerate(source, 1):
            line = line.strip()
            if line == "##FASTA":
                break
            if not line or line.startswith("#"):
                continue
            fields = line.split("\t")
            if len(fields) != 9:
                raise ValueError(f"{path}:{line_no}: expected 9 GFF3 columns")
            chrom, _, kind, start, end, _, strand, _, attrs = fields
            if kind != "gene":
                continue
            gene_id = ""
            for field in attrs.split(";"):
                key, sep, value = field.strip().partition("=")
                if key == "ID" and sep:
                    gene_id = value[5:] if value.startswith("gene:") else value
                    break
            if not gene_id:
                missing_ids += 1
                continue
            if gene_id in seen_ids:
                raise ValueError(f"{path}:{line_no}: duplicate gene ID {gene_id!r}")
            if strand not in {"+", "-"}:
                raise ValueError(f"{path}:{line_no}: {gene_id}: unknown strand {strand!r}")
            try:
                start, end = int(start), int(end)
            except ValueError as exc:
                raise ValueError(f"{path}:{line_no}: invalid gene coordinates") from exc
            if start < 1 or end < start:
                raise ValueError(f"{path}:{line_no}: invalid gene interval {start}..{end}")
            tss, tts = (start, end) if strand == "+" else (end, start)
            genes.append(Gene(chrom, strand, tss, tts, gene_id))
            seen_ids.add(gene_id)
    if missing_ids:
        print(f"WARNING: {path}: skipped {missing_ids} gene records without an ID.", file=sys.stderr)
    if not genes:
        raise ValueError(f"{path}: no gene records with an ID found")
    return genes


class ChromSignal:
    """Index the bedGraph intervals on one chromosome."""

    def __init__(self):
        self.starts = array("q")
        self.ends = array("q")
        self.values = array("d")
        self.ordered_disjoint = True
        self.search_ends = self.ends

    def add(self, start, end, value):
        if self.ends and start < self.ends[-1]:
            self.ordered_disjoint = False
        self.starts.append(start)
        self.ends.append(end)
        self.values.append(value)

    def build_index(self):
        if self.ordered_disjoint:
            return
        order = sorted(range(len(self.starts)), key=self.starts.__getitem__)
        self.starts = array("q", (self.starts[i] for i in order))
        self.ends = array("q", (self.ends[i] for i in order))
        self.values = array("d", (self.values[i] for i in order))
        # Prefix maxima preserve long intervals nested around shorter ones.
        self.search_ends = array("q", accumulate(self.ends, max))

    def window(self, left, right):
        """Return signal in ascending genomic order for [left, right)."""
        values = ["0.0"] * (right - left)
        first = bisect_right(self.search_ends, left)
        stop = bisect_left(self.starts, right)
        indices = range(first, stop)
        if not self.ordered_disjoint:
            # Paint the largest overlapping value last, including negative values.
            hits = (i for i in indices if self.ends[i] > left)
            indices = sorted(hits, key=self.values.__getitem__)
        for i in indices:
            start = max(self.starts[i], left) - left
            end = min(self.ends[i], right) - left
            values[start:end] = [str(self.values[i])] * (end - start)
        return values


def load_bedgraph(path, gene_chroms):
    tracks = {}
    file_chroms = set()
    with open_text(path) as source:
        for line_no, line in enumerate(source, 1):
            fields = line.split()
            if not fields or fields[0].startswith("#"):
                continue
            if fields[0] in {"track", "browser"} and (len(fields) < 2 or not fields[1].isdigit()):
                continue
            if len(fields) < 4:
                raise ValueError(f"{path}:{line_no}: expected 4 bedGraph columns")
            chrom = fields[0]
            try:
                start, end = int(fields[1]), int(fields[2])
                value = float(fields[3])
            except ValueError as exc:
                raise ValueError(f"{path}:{line_no}: invalid bedGraph coordinates or signal") from exc
            if start < 0 or end <= start or not math.isfinite(value):
                raise ValueError(f"{path}:{line_no}: invalid bedGraph interval or nonfinite signal")
            file_chroms.add(chrom)
            if chrom in gene_chroms:
                if chrom not in tracks:
                    tracks[chrom] = ChromSignal()
                tracks[chrom].add(start, end, value)
    if not tracks:
        expected = ", ".join(sorted(gene_chroms)[:8])
        found = ", ".join(sorted(file_chroms)[:8]) or "(none)"
        raise ValueError(f"{path}: no matching chromosomes. GFF3 examples: {expected}. "
                         f"bedGraph examples: {found}")
    missing = sorted(gene_chroms - file_chroms)
    if missing:
        print(f"WARNING: {path}: no intervals for {', '.join(missing)}. "
              "These chromosomes receive zero signal. Check chromosome names.", file=sys.stderr)
    for track in tracks.values():
        track.build_index()
    return tracks


def oriented_window(track, center1, radius, strand, coordinate_mode):
    # In gff-base mode, offset d maps to center1-1+d (+) or center1-1-d (-).
    # In deepwheat mode, get_seq.py slices [center1-radius, center1+radius).
    cut = center1 - 1 if coordinate_mode == "gff-base" and strand == "+" else center1
    values = track.window(cut - radius, cut + radius)
    if strand == "-":
        values.reverse()
    return values


def track_names(paths):
    names = []
    used = {"gene_id"}
    for path in paths:
        if path.suffix.lower() in GZIP_SUFFIXES:
            path = path.with_suffix("")
        base = path.stem
        name = base
        suffix = 1
        while name in used:
            name = f"{base}.{suffix}"
            suffix += 1
        names.append(name)
        used.add(name)
    return names


def write_output(path, names, genes, tracks, coordinate_mode):
    empty = ChromSignal()
    # Only publish the final filename once all genes have been written.
    with TemporaryDirectory(dir=path.parent, prefix=".get_epi-") as tmp_dir:
        staged = Path(tmp_dir) / "signal.tsv"
        with staged.open("w", encoding="utf-8", newline="\n") as out:
            out.write("\t".join(["gene_id", *names]) + "\n")
            for gene in genes:
                out.write(gene.gene_id)
                for track in tracks:
                    chrom = track.get(gene.chrom, empty)
                    tss = oriented_window(chrom, gene.tss, TSS_RADIUS, gene.strand, coordinate_mode)
                    tts = oriented_window(chrom, gene.tts, TTS_RADIUS, gene.strand, coordinate_mode)
                    out.write("\t" + ",".join(tss) + "," + ",".join(tts))
                out.write("\n")
        os.replace(staged, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-g", "--gff", required=True, type=Path, help="GFF3 gene annotation")
    parser.add_argument("-p", "--peaks", required=True, nargs="+", action="append", type=Path,
                        help="bedGraph tracks in model input order. May be repeated.")
    parser.add_argument("-o", "--out", required=True, help="Output prefix")
    parser.add_argument("--coordinate-mode", choices=("deepwheat", "gff-base"), default="deepwheat",
                        help="deepwheat matches GitHub get_seq.py (default). "
                             "gff-base puts the annotated nucleotide at offset zero on both strands.")
    args = parser.parse_args()

    paths = [p for group in args.peaks for p in group]
    names = track_names(paths)
    genes = parse_gff3(args.gff)
    chromosomes = {gene.chrom for gene in genes}
    print(f"Coordinate mode: {args.coordinate_mode}. Genes: {len(genes)}.", file=sys.stderr)
    tracks = [load_bedgraph(path, chromosomes) for path in paths]
    output = Path(f"{args.out}_signal_TSS±3k_TTS±2k.tsv")
    write_output(output, names, genes, tracks, args.coordinate_mode)
    print(f"Written output: {output}", file=sys.stderr)


if __name__ == "__main__":
    try:
        main()
    except (OSError, EOFError, ValueError, OverflowError) as error:
        sys.exit(f"get_epi.py: {error}")
