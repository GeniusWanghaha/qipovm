from src.evaluation import run_methods


def test_smoke_reproducible_small():
    config = {
        "dataset": "smoke_digits",
        "ways": 5,
        "shots": [1],
        "known_query_per_class": 20,
        "unknown_query": 100,
        "episodes": 3,
        "id_classes": [0, 1, 2, 3, 4],
        "ood_classes": [5, 6, 7, 8, 9],
        "feature_dim": 64,
    }
    a = run_methods(config, ["cosine", "qipovm"])
    b = run_methods(config, ["cosine", "qipovm"])
    assert a[["id_acc", "ood_auroc", "fpr95"]].equals(b[["id_acc", "ood_auroc", "fpr95"]])

