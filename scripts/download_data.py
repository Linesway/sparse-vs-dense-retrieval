"""Download the BEIR SciFact dataset into datasets/scifact."""
import os
from beir import util

DATASET = "scifact"
URL = f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{DATASET}.zip"


def main(out_dir: str = "datasets") -> None:
    os.makedirs(out_dir, exist_ok=True)
    path = util.download_and_unzip(URL, out_dir)
    print(f"Dataset available at: {path}")


if __name__ == "__main__":
    main()
