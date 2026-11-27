from pathlib import Path
from statistics import fmean
from transformers import T5TokenizerFast
from load_data import T5Dataset, load_lines

DATA_DIR = Path(__file__).resolve().parent / "data"
SPLITS = ("train", "dev")


def collect_before(split, tokenizer):
    nl = load_lines(DATA_DIR / f"{split}.nl")
    sql = load_lines(DATA_DIR / f"{split}.sql")
    nl_ids = tokenizer(nl, padding=False)["input_ids"]
    sql_ids = tokenizer(sql, padding=False)["input_ids"]
    return nl_ids, sql_ids


def collect_after(split):
    dataset = T5Dataset(DATA_DIR, split)
    nl_ids, _, sql_ids = zip(*dataset)
    return nl_ids, sql_ids


def summarize(nl_ids, sql_ids):
    num_of = len(nl_ids)
    mean_nl_len = fmean(len(question) for question in nl_ids)
    mean_sql_len = fmean(len(query) for query in sql_ids)
    vocab_nl = len({token for question in nl_ids for token in question})
    vocab_sql = len({token for query in sql_ids for token in query})

    return num_of, mean_nl_len, mean_sql_len, vocab_nl, vocab_sql




def print_table(title, stats):
    print(f"\n{title}")
    print("| Statistic | Train | Dev |")
    print("| --- | ---: | ---: |")
    labels = (
        "Number of examples",
        "Mean question length",
        "Mean SQL length",
        "Question vocabulary size",
        "SQL vocabulary size",
    )
    for label, train, dev in zip(labels, stats["train"], stats["dev"], strict=True):
        if isinstance(train, float):
            train, dev = f"{train:.2f}", f"{dev:.2f}"
        print(f"| {label} | {train} | {dev} |")


def main():
    tokenizer = T5TokenizerFast.from_pretrained("google-t5/t5-small")
    before = {
        split: summarize(*collect_before(split, tokenizer)) for split in SPLITS
    }
    after = {split: summarize(*collect_after(split)) for split in SPLITS}

    print_table("Before preprocessing", before)
    print_table("After preprocessing", after)


if __name__ == "__main__":
    main()
