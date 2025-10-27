import pandas as pd
from pathlib import Path

def import_test_set():
    PATH_PREFIX = Path(__file__).resolve().parent
    PATH = "/./../data/"
    FILE_NAME = "topk_test_set_if.csv"
    test_set = pd.read_csv(f"{PATH_PREFIX}{PATH}{FILE_NAME}", sep="\t")

    return test_set
