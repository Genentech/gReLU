import os
import warnings

import pandas as pd
from torch import Tensor, nn

from grelu.lightning import LightningModel
from grelu.variant import check_reference, filter_variants, predict_variant_effects

cwd = os.path.realpath(os.path.dirname(__file__))


def test_filter_variants():
    df = pd.DataFrame(
        {
            "chrom": ["chr1"] * 6,
            "pos": range(1, 7),
            "ref": ["A", "AAAA", "T", "A", "-", "C"],
            "alt": ["C", "-", "GG", "-", "G", "N"],
        }
    )
    assert filter_variants(
        df, max_insert_len=3, max_del_len=3, standard_bases=True
    ).equals(df.iloc[[0, 2, 3, 4], :])
    assert filter_variants(
        df, max_insert_len=0, max_del_len=0, standard_bases=True
    ).equals(df.iloc[[0], :])
    # keep nonstandard bases, only filter by length
    assert filter_variants(
        df, max_insert_len=0, max_del_len=0, standard_bases=False
    ).equals(df.iloc[[0, 5], :])
    assert filter_variants(
        df, max_insert_len=None, max_del_len=None, standard_bases=False
    ).equals(df)


variant_file = os.path.join(cwd, "files", "test_variants.txt")
variants = pd.read_table(variant_file, usecols=(0, 1, 2))
variants["ref"] = variants.variation.apply(lambda x: x.split(">")[0])
variants["alt"] = variants.variation.apply(lambda x: x.split(">")[1].split(",")[0])
variants = variants[["chrom", "pos", "ref", "alt"]]


def test_check_reference():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        check_reference(variants)


def test_predict_variant_effects_check_reference(monkeypatch):
    """check_reference=True must run the checker rather than calling the flag."""
    calls = {}

    def fake_check(variants, genome="hg38", null_string="-"):
        calls["genome"] = genome
        calls["n"] = len(variants)

    def fake_dataset(*args, **kwargs):
        calls["dataset"] = True
        return object()

    class Dummy:
        def add_transform(self, prediction_transform):
            return None

        def reset_transform(self):
            return None

        def predict_on_dataset(self, dataset, **kwargs):
            return "preds"

    monkeypatch.setattr("grelu.variant.check_reference", fake_check)
    monkeypatch.setattr("grelu.variant.VariantDataset", fake_dataset)

    variants = pd.DataFrame(
        {"chrom": ["chr1"], "pos": [100], "ref": ["A"], "alt": ["C"]}
    )
    out = predict_variant_effects(
        variants,
        Dummy(),
        seq_len=8,
        genome="testhg",
        check_reference=True,
        compare_func=None,
        return_ad=False,
    )
    assert out == "preds"
    assert calls == {"genome": "testhg", "n": 1, "dataset": True}

    calls.clear()
    predict_variant_effects(
        variants,
        Dummy(),
        seq_len=8,
        genome="testhg",
        check_reference=False,
        compare_func=None,
        return_ad=False,
    )
    assert calls == {"dataset": True}


def test_predict_variant_effects():
    model = LightningModel(
        model_params={
            "model_type": "ConvModel",
            "n_tasks": 2,
            "n_conv": 0,
            "stem_channels": 2,
            "stem_kernel_size": 1,
            "act_func": None,
            "norm": False,
            "final_pool_func": "avg",
        },
        train_params={
            "task": "regression",
            "loss": "MSE",
        },
    )

    weight = Tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, -1.0]]).unsqueeze(2)
    bias = Tensor([0.0, 0.0])
    model.model.embedding.conv_tower.blocks[0].conv.bias = nn.Parameter(bias)
    model.model.embedding.conv_tower.blocks[0].conv.weight = nn.Parameter(weight)

    effects = predict_variant_effects(
        variants, model, seq_len=3, compare_func="divide", return_ad=False
    )
    assert effects.shape == (31, 2, 1)
