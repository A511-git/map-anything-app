# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

import copy
import json

import pytest
import torch
import torch.nn as nn

from mapanything.models.mapanything import model as model_module
from mapanything.models.mapanything.model import (
    MapAnything,
    dinov2_hub_load,
    load_mapanything_without_hub_dinov2,
)


@pytest.mark.parametrize(
    ("encoder_config", "expected_torch_hub_pretrained"),
    [
        ({"encoder_str": "dinov2", "uses_torch_hub": True}, False),
        (
            {
                "encoder_str": "dinov2",
                "uses_torch_hub": True,
                "torch_hub_pretrained": True,
            },
            False,
        ),
        ({"encoder_str": "radio", "uses_torch_hub": True}, None),
    ],
)
def test_from_pretrained_configures_encoder_weight_loading(
    monkeypatch, tmp_path, encoder_config, expected_torch_hub_pretrained
):
    captured_kwargs = {}
    original_encoder_config = copy.deepcopy(encoder_config)
    (tmp_path / "config.json").write_text(
        json.dumps({"encoder_config": encoder_config}),
        encoding="utf-8",
    )

    def capture_init(self, **kwargs):
        nn.Module.__init__(self)
        captured_kwargs.update(kwargs)

    monkeypatch.setattr(MapAnything, "__init__", capture_init)
    monkeypatch.setattr(
        MapAnything,
        "_load_as_safetensor",
        staticmethod(lambda model, *_args, **_kwargs: model),
    )

    MapAnything.from_pretrained(
        tmp_path,
        local_files_only=True,
    )

    assert (
        captured_kwargs["encoder_config"].get("torch_hub_pretrained")
        is expected_torch_hub_pretrained
    )
    assert encoder_config == original_encoder_config


def test_from_pretrained_builds_dinov2_without_torch_hub(monkeypatch, tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps({"encoder_config": {"encoder_str": "dinov2", "uses_torch_hub": True}}),
        encoding="utf-8",
    )
    created = {}

    def builder(name):
        created["name"] = name
        return "local-encoder"

    def forbidden(*_args, **_kwargs):
        raise AssertionError("torch.hub.load should not run")

    def init_that_asks_for_dinov2(self, **_kwargs):
        nn.Module.__init__(self)
        created["loaded"] = torch.hub.load(
            "facebookresearch/dinov2", "dinov2_vitg14", pretrained=True
        )

    monkeypatch.setattr(model_module, "build_local_dinov2", builder)
    monkeypatch.setattr(torch.hub, "load", forbidden)
    monkeypatch.setattr(MapAnything, "__init__", init_that_asks_for_dinov2)
    monkeypatch.setattr(
        MapAnything,
        "_load_as_safetensor",
        staticmethod(lambda model, *_args, **_kwargs: model),
    )

    MapAnything.from_pretrained(tmp_path, local_files_only=True)

    assert created["name"] == "dinov2_vitg14"
    assert created["loaded"] == "local-encoder"
    assert torch.hub.load is forbidden


def test_other_hub_repos_stay_on_torch_hub():
    def original(repo, model, *_args, **kwargs):
        return (repo, model, kwargs.get("pretrained"))

    assert dinov2_hub_load(original, "somewhere/else", "model", pretrained=True) == (
        "somewhere/else",
        "model",
        True,
    )


def test_local_dinov2_failure_uses_torch_hub(monkeypatch):
    def builder(_name):
        raise RuntimeError("local encoder unavailable")

    def original(repo, model, *_args, **kwargs):
        return (repo, model, kwargs.get("pretrained"))

    monkeypatch.setattr(model_module, "build_local_dinov2", builder)
    assert dinov2_hub_load(
        original, "facebookresearch/dinov2", "dinov2_vitg14", pretrained=False
    ) == ("facebookresearch/dinov2", "dinov2_vitg14", False)


def test_checkpoint_mismatch_retries_with_torch_hub():
    calls = {"n": 0}
    original = torch.hub.load
    seen = []

    def load_fn():
        calls["n"] += 1
        seen.append(torch.hub.load)
        if calls["n"] == 1:
            raise RuntimeError("checkpoint does not fit")
        return "loaded"

    assert load_mapanything_without_hub_dinov2(load_fn) == "loaded"
    assert calls["n"] == 2
    assert seen[1] is original
    assert torch.hub.load is original
