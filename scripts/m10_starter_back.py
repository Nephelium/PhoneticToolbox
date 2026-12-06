"""JD2 static IPA starters from postalveolar through glottal places.

These are editable geometric starting points, calibrated with the native
``m10/r21`` model.  Affricates show the closure phase.  Trills and taps show a
near-contact phase.  Ejectives and clicks have a closed, undriven glottal
source: a static pose does not implement their pressure changes or release.
The JD2 model retains a small posterior gap in the uvular stop starter, and
the velar lateral is a posterior narrowing with anterior side relief rather
than a verified reconstruction of a posterior lateral air channel.
"""

from copy import deepcopy


PLACES = frozenset(("龈后", "卷舌", "龈-腭", "硬腭", "软腭", "小舌", "咽/会厌", "喉"))

# Native JD2 shapes are read through the same Engine as the generated library.
# Changes are named rather than positional so the 19-parameter order remains
# the Engine contract.  Larynx / local shape controls use the shared cm units.
_RECIPES = {
    "post_stop": ("tt-postalveolar-closure(a)", {}, {}),
    "post_pal_stop": (
        "tt-postalveolar-closure(a)",
        {"TCX": 1.7, "TCY": -1.2, "TBX": 3.2, "TBY": .85}, {},
    ),
    "post_fric": ("tt-postalveolar-fricative(a)", {"TS3": .32}, {}),
    "post_flat_fric": (
        "tt-postalveolar-fricative(a)", {"LP": .1, "TBY": .8, "TS3": .31}, {},
    ),
    "post_trill": ("tt-postalveolar-closure(a)", {"TTY": .30, "TS3": .04}, {}),
    "post_lat_fric": ("tt-postalveolar-lateral(a)", {"TS3": -.35}, {}),
    "post_lateral": ("tt-postalveolar-lateral(a)", {"TS3": -.70}, {}),
    "retro_stop": (
        "tt-postalveolar-closure(a)",
        {"TCX": .5, "TCY": -2., "TTX": 3., "TTY": 1.5,
         "TBX": 2.4, "TBY": -.6, "TS3": 0.}, {},
    ),
    "retro_fric": (
        "tt-postalveolar-closure(a)",
        {"TCX": .5, "TCY": -2., "TTX": 3., "TTY": 1.5,
         "TBX": 2.4, "TBY": -.6, "TS3": .31, "LP": .1}, {},
    ),
    "retro_approx": (
        "tt-postalveolar-closure(a)",
        {"TCX": .5, "TCY": -2., "TTX": 3., "TTY": .65,
         "TBX": 2.4, "TBY": -.6, "TS3": .05}, {},
    ),
    "retro_tap": (
        "tt-postalveolar-closure(a)",
        {"TCX": .5, "TCY": -2., "TTX": 3.2, "TTY": 1.1,
         "TBX": 2.4, "TBY": -.6, "TS3": .04}, {},
    ),
    "retro_lateral": (
        "tt-postalveolar-closure(a)",
        {"TCX": .5, "TCY": -2., "TTX": 3., "TTY": 1.5,
         "TBX": 2.4, "TBY": -.6, "TS3": -.65}, {},
    ),
    "alveopal_stop": (
        "tt-postalveolar-fricative(i)",
        {"TCX": 1.9, "TCY": -.9, "TTX": 4.1, "TTY": .65,
         "TBX": 3.6, "TBY": 1.2, "LP": .1, "TS3": 0.}, {},
    ),
    "alveopal_fric": (
        "tt-postalveolar-fricative(i)",
        {"TCX": 1.9, "TCY": -.9, "TTX": 4.3, "TTY": .5,
         "TBX": 3.6, "TBY": 1.2, "LP": .1, "TS3": .32}, {},
    ),
    "palatal_stop": (
        "tb-palatal-fricative(a)",
        {"TCX": 1.6, "TCY": -.6, "TBX": 2.8, "TBY": 2.2,
         "TS2": 0., "TS3": 0.}, {},
    ),
    "palatal_fric": ("tb-palatal-fricative(a)", {"TS2": .3, "TS3": .32}, {}),
    "palatal_approx": ("i", {}, {}),
    "palatal_lateral": (
        "tt-postalveolar-lateral(a)",
        {"TCX": 1.8, "TCY": -.9, "TTX": 3.4, "TTY": 1.5,
         "TBX": 3., "TBY": 1.2, "TS3": -.8}, {},
    ),
    "velar_stop": ("tb-velar-closure(a)", {}, {}),
    "velar_fric": ("tb-velar-closure(a)", {"TCY": -.9, "TS2": .30}, {}),
    "velar_approx": ("tb-velar-closure(a)", {"TCY": -1.3, "TS2": 0.}, {}),
    "velar_lateral": (
        "tb-velar-closure(a)", {"TCY": -1.15, "TS2": 0., "TS3": -.8}, {},
    ),
    "uvular_stop": (
        "tb-velar-closure(a)",
        {"TCX": -.5, "TCY": .5, "VS": 1., "TS1": .3,
         "TS2": .15, "TS3": .15}, {},
    ),
    "uvular_fric": ("tb-uvular-fricative(a)", {"TS2": .65}, {}),
    "uvular_approx": (
        "tb-uvular-fricative(a)", {"TCY": -1.35, "TS2": .2}, {},
    ),
    "uvular_trill": (
        "tb-uvular-fricative(a)", {"TCY": -1.20, "TS2": .3}, {},
    ),
    "pharyngeal_fric": (
        "a", {"HX": 0., "HY": -4.2, "JA": -3., "TCX": -.5,
              "TCY": -1.5, "TRX": -3.1, "TRY": -2.5},
        {"manual_root": True},
    ),
    "pharyngeal_approx": (
        "a", {"HX": 0., "HY": -4.2, "JA": -3., "TCX": -.5,
              "TCY": -1.5, "TRX": -2.7, "TRY": -2.5},
        {"manual_root": True},
    ),
    "epiglottal_fric": (
        "a", {"HX": 0., "HY": -4., "JA": -3., "TCX": -.5,
              "TCY": -1.5, "TRX": -4., "TRY": -4.5},
        {"manual_root": True},
    ),
    "epiglottal_stop": (
        "a", {"HX": 0., "HY": -3.8, "JA": -3., "TCX": -.5,
              "TCY": -1.5, "TRX": -4., "TRY": -6.},
        {"manual_root": True},
    ),
    "glottal": ("a", {}, {}),
    "post_click": (
        "tt-postalveolar-closure(a)",
        {"TCX": .4, "TCY": .25, "TBX": 2.5, "TBY": -.2,
         "TTX": 4.2, "TTY": .6, "TS3": 0.}, {},
    ),
    "palatal_click": (
        "tt-postalveolar-closure(a)",
        {"TCX": .4, "TCY": .25, "TBX": 3.4, "TBY": 1.7,
         "TTX": 4.2, "TTY": .6, "TS3": 0.}, {},
    ),
}

_FAMILY = {
    "龈后": {"stop": "post_stop", "fric": "post_fric", "trill": "post_trill",
           "lateral_fric": "post_lat_fric", "lateral": "post_lateral"},
    "卷舌": {"stop": "retro_stop", "fric": "retro_fric", "tap": "retro_tap",
           "approx": "retro_approx", "lateral": "retro_lateral"},
    "龈-腭": {"stop": "alveopal_stop", "fric": "alveopal_fric"},
    "硬腭": {"stop": "palatal_stop", "fric": "palatal_fric",
           "approx": "palatal_approx", "lateral": "palatal_lateral"},
    "软腭": {"stop": "velar_stop", "fric": "velar_fric",
           "approx": "velar_approx", "lateral": "velar_lateral"},
    "小舌": {"stop": "uvular_stop", "fric": "uvular_fric",
           "approx": "uvular_approx", "trill": "uvular_trill"},
    "咽/会厌": {"stop": "epiglottal_stop", "fric": "pharyngeal_fric",
             "approx": "pharyngeal_approx"},
    "喉": {"stop": "glottal", "fric": "glottal"},
}

_MANNERS = {
    "爆发音": "stop", "鼻音": "stop", "颤音": "trill", "拍音或闪音": "tap",
    "擦音": "fric", "边擦音": "lateral_fric", "近音": "approx",
    "边近音": "lateral", "塞擦音": "stop", "边塞擦音": "stop", "内爆音": "stop",
}

_VOICELESS = frozenset((
    "t̠ʰ", "t̠", "t̠ʲ", "ʈ", "ʈʰ", "c", "cʰ", "k", "kʰ", "q", "qʰ", "ʡ", "ʔ",
    "ʃ", "s̠", "ʂ", "ɕ", "ç", "x", "χ", "ħ", "ʜ", "h", "ɬ̠",
    "t̠͡s̠", "t͡ʃ", "ʈ͡ʂ", "t͡ɕ", "c͡ç", "k͡x", "q͡χ", "ʡ͡ħ",
))
_EJECTIVE_FRICATIVES = frozenset(("ʃʼ", "ʂʼ", "çʼ", "xʼ", "χʼ"))


def _source(voiceless, *, aspiration=False, closed=False, breathy=False, stop=False, frication=False):
    # Ordinary voicing refers to the speaker's modal shape. A source calibrated
    # for one sound keeps its own numbers under the neutral label ``custom``.
    if closed:
        return dict(mode="custom", pressure_pa=0., opening_mm=0.,
                    posterior_gap_mm2=0., vibration=0., audition_gain_db=0.)
    if voiceless:
        return dict(mode="custom", pressure_pa=800., opening_mm=2. if aspiration else 1.2,
                    posterior_gap_mm2=8. if aspiration else 6., vibration=0., audition_gain_db=0.)
    if frication and not breathy:
        return dict(mode="custom", pressure_pa=1580., opening_mm=.52,
                    posterior_gap_mm2=6., vibration=1., audition_gain_db=0.)
    if not breathy and not stop:
        return dict(mode="modal")
    return dict(mode="custom", pressure_pa=650. if stop else 800.,
                opening_mm=.65 if breathy else .15,
                posterior_gap_mm2=6. if breathy else 1.5,
                vibration=.65 if breathy else 1., audition_gain_db=0.)


def build(engine, rows):
    """Return exact chart-symbol keys for the eight posterior JD2 columns.

    ``rows`` contains ``symbol``, ``place`` and ``manner`` using the M17
    extended chart's exact Chinese headings.  The function does not change
    native geometry mode or mutate caller rows.  Unexpected chart cells fail
    explicitly so new entries cannot silently inherit an unrelated pose.
    """
    if engine.speaker != "JD2":
        raise ValueError("Posterior IPA starter calibration requires the JD2 speaker")
    index = {name: i for i, name in enumerate(engine.names)}
    if len(index) != 19:
        raise ValueError("Expected the 19-parameter JD2 vocal-tract contract")
    result = {}
    for row in rows:
        place, manner, symbol = row["place"], row["manner"], row["symbol"]
        if place not in PLACES:
            continue
        ejective, click = manner == "喷音", manner == "啧音"
        if click:
            recipe = {"ǃ": "post_click", "ǂ": "palatal_click"}[symbol]
            kind = "stop"
        else:
            kind = ("fric" if symbol in _EJECTIVE_FRICATIVES else "stop") if ejective else _MANNERS[manner]
            recipe = _FAMILY[place][kind]
            if place == "龈后" and kind == "stop" and "ʲ" in symbol:
                recipe = "post_pal_stop"
            if symbol in ("s̠", "z̠", "t̠͡s̠", "d̠͡z̠") and kind == "fric":
                recipe = "post_flat_fric"
            if symbol in ("ʜ", "ʢ"):
                recipe = "epiglottal_fric"
        native, changes, extras = _RECIPES[recipe]
        params = engine.preset(native).copy()
        for name, value in changes.items():
            params[index[name]] = value
        # A negative VO is the native shut-port setting, not a negative area.
        params[index["VO"]] = .5 if manner == "鼻音" else -.1
        voiceless = symbol in _VOICELESS or "̊" in symbol or "̥" in symbol or ejective or click
        pose = dict(params=engine.validated(params).tolist(), lip_width=1.,
                    tongue_shape=[0., 0., 0., 0.], lip_shape=[0., 0., 0., 0.],
                    larynx_height=-.15 if manner == "内爆音" else .15 if ejective else 0.,
                    manual_root=False, f0=120.,
                    source=_source(voiceless, aspiration="ʰ" in symbol,
                                   closed=ejective or click or symbol == "ʔ",
                                   breathy=symbol == "ɦ", stop=kind == "stop",
                                   # The tight lower-throat ʢ starter loses its
                                   # periodic component with the wider source.
                                   frication=kind in ("fric", "lateral_fric") and symbol != "ʢ"))
        pose.update(deepcopy(extras))
        if symbol == "ʒ":
            pose["params"][index["TTY"]] -= .30
            pose["params"][index["TBY"]] -= .20
            pose["source"]["opening_mm"] = .60
        elif symbol == "ɮ̠":
            pose["params"][index["TS3"]] = -.83
            pose["params"][index["TBY"]] += 1.0
            pose["source"].update(opening_mm=.25, posterior_gap_mm2=5.)
        elif symbol == "ʢ":
            # The wide glottal opening used for oral fricatives devoices this
            # strongly constricted posture. Increase pressure only.
            pose["source"]["pressure_pa"] = 970.
        elif symbol == "ɦ":
            pose["source"].update(pressure_pa=1050., opening_mm=.70)
        if symbol in result:
            raise ValueError("Duplicate IPA chart symbol: " + symbol)
        result[symbol] = pose
    return result
