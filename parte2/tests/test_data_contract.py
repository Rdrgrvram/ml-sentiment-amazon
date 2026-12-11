from parte2.src.common import load_config
from parte2.src.data import STAR_TITLE_RE, load_dataframe, load_splits


def test_dataset_contract_and_fixed_test_split():
    cfg = load_config()
    df = load_dataframe(cfg)
    splits = load_splits(cfg)
    assert len(df) == 49_998
    assert len(splits.test) == 10_000
    assert len(splits.train) + len(splits.validation) + len(splits.test) == len(df)
    assert set(df[cfg["data"]["label_col"]]) == {"negativo", "neutro", "positivo"}
    assert not set(splits.train.row_id) & set(splits.test.row_id)
    assert not set(splits.validation.row_id) & set(splits.test.row_id)
    if cfg["data"].get("strip_star_titles", True):
        # Ninguna reseña debe conservar un título automático seguido de cuerpo.
        assert not df[cfg["data"]["text_col"]].str.contains(
            r"^\s*(?:one|two|three|four|five) stars?\b[.!]*\s+\S",
            case=False,
            regex=True,
        ).any()
