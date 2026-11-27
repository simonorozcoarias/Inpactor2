#!/usr/bin/env python3
"""Classify already delimited LTR-RT candidates using the Inpactor2 models.

Place this script beside Inpactor2.py and run it in the Inpactor2 environment.
Each FASTA record is classified in its input orientation. The predictions file
uses the native eight-column format, with record-local, zero-based half-open
coordinates and '-' in the detection and curation score columns.
"""

import argparse
import os
import sys
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory


PREDICTIONS_NAME = "Inpactor2_predictions.tab"
LIBRARY_NAME = "Inpactor2_library.fasta"
CLASSIFY_BATCH_SIZE = 256
AMBIGUOUS_BASES = "RYSWKMBDHV"
TO_N = str.maketrans(dict.fromkeys(AMBIGUOUS_BASES, "N"))
DNA_BASES = set("ACGTN" + AMBIGUOUS_BASES)


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def input_records(records):
    seen = set()
    for record in records:
        element_id = record.id.split("#", 1)[0]
        sequence = str(record.seq)
        if not element_id or not sequence:
            raise ValueError("Every FASTA record must have an ID and a sequence.")
        if element_id in seen:
            raise ValueError("Duplicate FASTA ID before '#': {}".format(element_id))
        dna = sequence.upper()
        invalid = set(dna) - DNA_BASES
        if invalid:
            raise ValueError("{}: invalid DNA bases {}".format(element_id, sorted(invalid)))
        seen.add(element_id)
        yield element_id, sequence, dna.translate(TO_N)


def classify_fasta(fasta_path, output_dir, threads, batch_size):
    os.environ["OPENBLAS_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

    from Bio import SeqIO
    import numpy as np
    import tensorflow as tf
    from Inpactor2 import (
        Inpactor2_Class,
        fasta2one_hot,
        kmer_extractor_model,
        process_single_fasta_output,
    )

    tf.config.threading.set_intra_op_parallelism_threads(threads)
    tf.config.threading.set_inter_op_parallelism_threads(1)

    # The CNN sums each filter over sequence positions, so width can vary
    # between batches while the number and order of output features stay fixed.
    extractor = kmer_extractor_model(tf.TensorSpec((None, 5, None), tf.float32))
    total = 0
    with TemporaryDirectory(prefix=".inpactor2_classify_", dir=output_dir) as temporary:
        staging = Path(temporary)
        with fasta_path.open(encoding="utf-8") as source, \
                (staging / PREDICTIONS_NAME).open("w", encoding="utf-8", newline="\n") as table, \
                (staging / LIBRARY_NAME).open("w", encoding="utf-8", newline="\n") as library:
            records = input_records(SeqIO.parse(source, "fasta"))
            while True:
                block = list(islice(records, CLASSIFY_BATCH_SIZE))
                if not block:
                    break

                feature_batches = []
                for start in range(0, len(block), batch_size):
                    batch = block[start:start + batch_size]
                    width = max(6, max(len(dna) for _, _, dna in batch))
                    encoded = np.stack([fasta2one_hot(dna, width)[0] for _, _, dna in batch])
                    features = extractor(encoded[..., np.newaxis], training=False).numpy()
                    feature_batches.append(features)

                lineages, probabilities = Inpactor2_Class(np.concatenate(feature_batches, axis=0))
                for (element_id, sequence, _), lineage, probability in zip(block, lineages, probabilities):
                    length = len(sequence)
                    table.write("{}\t0\t{}\t{}\t{}\t-\t-\t{}\n".format(
                        element_id, length, length, lineage, str(probability)
                    ))
                    native_id = "{}#0#{}#-#{}".format(element_id, length, lineage)
                    _, fasta_text = process_single_fasta_output((total, sequence, native_id, False))
                    library.write(fasta_text)
                    total += 1

        if total == 0:
            raise ValueError("No sequences found in the input FASTA.")
        for name in (PREDICTIONS_NAME, LIBRARY_NAME):
            (staging / name).replace(output_dir / name)

    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-f", "--file", type=Path, required=True, help="FASTA of LTR-RT candidates")
    parser.add_argument("-o", "--output-dir", type=Path, required=True, help="Output directory")
    parser.add_argument("-t", "--threads", type=positive_int, default=4, help="CPU threads (default: 4)")
    parser.add_argument("-b", "--batch-size", type=positive_int, default=1,
                        help="Sequences per CNN batch (default: 1)")
    args = parser.parse_args()

    try:
        if not args.file.is_file():
            raise ValueError("Input FASTA not found: {}".format(args.file))
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for name in (PREDICTIONS_NAME, LIBRARY_NAME):
            path = args.output_dir / name
            if path.exists() or path.is_symlink():
                raise ValueError("Output already exists: {}".format(path))
        total = classify_fasta(args.file, args.output_dir, args.threads, args.batch_size)
    except (OSError, ValueError, ImportError) as error:
        parser.exit(1, "{}: {}\n".format(parser.prog, error))

    print("Classified {} FASTA records in {}".format(total, args.output_dir), file=sys.stderr)


if __name__ == "__main__":
    main()
