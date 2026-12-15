import csv


def test_inspection_accepts_long_real_content_csv_fields(tmp_path):
    from saturo.experiments.workloads.inspect_workloads import read_rows
    path = tmp_path / "long.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["prompt", "prompt_len", "output_len"])
        writer.writeheader()
        writer.writerow({"prompt": "x" * 200000, "prompt_len": 200000, "output_len": 1})
    csv.field_size_limit(131072)
    assert len(read_rows(str(path))[0]["prompt"]) == 200000
