"""Build JD2 R21 vowel and additional-consonant *starting* configurations.

The eight existing built-in vowel shapes retain their native parameters.  New
shapes are deterministic combinations of the same JD2 shapes, with explicitly
recorded articulatory adjustments.  These are editable model configurations,
not recordings or speaker-independent IPA acoustic targets.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any


# symbol: ((native shape, weight), ...), parameter overrides, lip width.
# New central and rounded counterparts were checked with the R21 transfer
# function at 65 sections.  The adjustments separate height/frontness families
# without fitting a live synthesis session or rewriting the native anchors.
_RECIPES: dict[str, tuple[tuple[tuple[str, float], ...], dict[str, float], float]] = {
    "i": ((("i", 1.),), {}, 1.),
    "y": ((("y", 1.),), {}, 1.),
    "ɨ": ((("i", .52), ("u", .48)), {"LP": -.07, "LD": .85}, 1.),
    "ʉ": ((("y", .55), ("u", .45)),
          {"JA": -3.544261, "TCX": 2.185288, "TCY": -.819504, "LD": .352494}, 1.),
    "ɯ": ((("u", 1.),),
          {"LP": -.07, "JA": -3.674001, "TCX": .430851, "TCY": -.907915, "LD": .820544}, 1.),
    "u": ((("u", 1.),), {}, 1.),
    "ɪ": ((("I", .75), ("E", .25)), {}, 1.),
    "ʏ": ((("Y", .65), ("y", .35)), {}, 1.),
    "ʊ": ((("U", 1.),), {}, 1.),
    "e": ((("e", 1.),), {}, 1.),
    "ø": ((("2", 1.),), {}, 1.),
    "ɘ": ((("e", .5), ("u", .5)),
          {"LP": -.05, "JA": -2.778954, "TCX": 1.493835, "TCY": -1.107129, "LD": .857756}, 1.),
    "ɵ": ((("2", .5), ("o", .5)),
          {"JA": -5.56902, "TCX": 1.698721, "TCY": -1.341761, "LD": .389182}, 1.),
    "ɤ": ((("o", 1.),), {"LP": -.07, "LD": .9}, 1.),
    "o": ((("o", 1.),), {}, 1.),
    "ə": ((("@", .6), ("6_low", .4)), {}, 1.),
    "ɛ": ((("E", 1.),), {}, 1.),
    "œ": ((("9", .7), ("6_low", .3)), {"LP": .5, "LD": .8}, 1.),
    "ɜ": ((("E", .4), ("6_low", .6)), {}, 1.),
    "ɞ": ((("9", .45), ("O", .55)),
          {"JA": -5.380721, "TCX": -.055307, "TCY": -2.142842, "LD": .888794}, 1.),
    "ʌ": ((("O", 1.),), {"LP": -.07, "LD": .95}, 1.),
    "ɔ": ((("O", 1.),), {}, 1.),
    "æ": ((("E", .55), ("6_low", .45)),
          {"JA": -5.7, "TCX": 1.55, "LD": 1.5, "TBY": -1.5}, 1.),
    "ɐ": ((("6_low", 1.),), {}, 1.),
    "a": ((("a", 1.),), {}, 1.),
    "ɶ": ((("E", .45), ("a", .55)),
          {"LP": .6, "JA": -6.239838, "TCX": .56123, "TCY": -1.679997, "LD": 1.794446}, 1.),
    "ɑ": ((("a", 1.),),
          {"JA": -6.957019, "TCX": -.148806, "TCY": -2.076722, "LD": 1.908449}, 1.),
    "ɒ": ((("a", .6), ("O", .4)),
          {"LP": .5, "JA": -6.813118, "TCX": -.393523, "TCY": -2.449627, "LD": 1.799867}, 1.),
}


def _parameters(engine: Any, recipe: tuple) -> list[float]:
    anchors, overrides, _width = recipe
    shapes = [(engine.preset(name), weight) for name, weight in anchors]
    total = sum(weight for _shape, weight in shapes)
    params = [sum(float(shape[i]) * weight for shape, weight in shapes) / total
              for i in range(engine.ntract)]
    for name, value in overrides.items():
        params[engine.names.index(name)] = float(value)
    return [float(value) for value in engine.validated(params)]


def _record(engine: Any, params: list[float], *, voiced: bool = True,
            lip_width: float = 1.) -> dict[str, Any]:
    return {
        "params": params,
        "lip_width": lip_width,
        "f0": float(engine.default_f0),
        "manual_root": False,
        "larynx_height": 0.,
        # Voiced starters refer to the speaker's modal shape. The open glottis
        # of the voiceless ones is a calibrated value and keeps its numbers.
        "source": {"mode": "modal"} if voiced else {
            "mode": "custom",
            "pressure_pa": 800.,
            "opening_mm": 1.2,
            "posterior_gap_mm2": 6.,
            "vibration": 0.,
            "audition_gain_db": 0.,
        },
    }


def _extra(engine: Any, symbol: str) -> dict[str, Any]:
    if symbol in ("ʍ", "w", "ɥ"):
        recipe = ((("y" if symbol == "ɥ" else "u", 1.),), {"LD": .16}, .9)
        return _record(engine, _parameters(engine, recipe), voiced=symbol != "ʍ", lip_width=.9)
    if symbol == "ɧ":
        # A dorsal constriction accompanies the postalveolar constriction.
        # A single held pose cannot establish the perceptual category /ɧ/.
        params = list(map(float, engine.preset("tt-postalveolar-fricative(a)")))
        dorsal = engine.preset("tb-velar-closure(a)")
        for name in ("HX", "HY", "TCX", "TCY"):
            i = engine.names.index(name)
            params[i] = .35 * float(dorsal[i]) + .65 * params[i]
        return _record(engine, list(map(float, engine.validated(params))), voiced=False)
    raise ValueError(f"Unknown JD2 additional consonant: {symbol}")


def build(engine: Any, rows: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Return only the requested vowel/extra symbols without changing the engine.

    The caller owns chart deduplication and merges author presets afterwards.
    Unknown symbols fail explicitly so a changed chart cannot lose coverage.
    """
    if engine.speaker != "JD2" or engine.geometry_method != "m10/r21" or engine.ntract != 19:
        raise ValueError("The starter configurations require the 19-parameter JD2 R21 model")
    records: dict[str, dict[str, Any]] = {}
    for row in rows:
        symbol, manner = str(row["symbol"]), row["manner"]
        if manner == "vowel":
            if symbol not in _RECIPES:
                raise ValueError(f"Unknown JD2 starter vowel: {symbol}")
            recipe = _RECIPES[symbol]
            records[symbol] = _record(engine, _parameters(engine, recipe), lip_width=recipe[2])
        elif manner == "extra":
            records[symbol] = _extra(engine, symbol)
        else:
            raise ValueError(f"Unexpected starter manner: {manner}")
    return records
