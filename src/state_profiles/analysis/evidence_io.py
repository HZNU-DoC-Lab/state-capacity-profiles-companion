"""Read saved measurements without pandas numeric inference on hash strings."""
from pyarrow import csv, string

def measurements(path):
    options=csv.ConvertOptions(column_types={'stimuli_sha256':string()})
    table=csv.read_csv(str(path),read_options=csv.ReadOptions(use_threads=False),convert_options=options)
    return table.to_pandas(use_threads=False)
