#!/usr/bin/env python
import argparse
import glob
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description='Merge metric CSV files into one summary CSV.')
    parser.add_argument('--inputs', required=True, help='Glob pattern, e.g. runs/*/metrics.csv')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()

    paths = sorted(glob.glob(args.inputs))
    if not paths:
        raise FileNotFoundError(f'No files matched: {args.inputs}')

    frames = []
    for p in paths:
        df = pd.read_csv(p)
        df['source_file'] = p
        frames.append(df)

    out = pd.concat(frames, ignore_index=True)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    print(f'Wrote merged summary to: {out_path}')


if __name__ == '__main__':
    main()
