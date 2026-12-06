"""JD2/R21 starter poses for the first six columns of the M17 IPA matrix.

These are editable static articulations, in an /a/ context. An affricate stores
its closure, a tap stores its contact, and a trill stores a near-contact pose.
The nonpulmonic entries describe pre-release geometry only: a lowered/raised
larynx is not an implementation of the implosive/ejective airstream mechanism,
and a doubly sealed click chamber does not generate suction or a release.

Native shape names refer to the repository's VTL JD2.speaker. Small explicit
adaptations were inspected with the repository's m10/r21 native geometry.
The central generator remains responsible for retaining author-made presets.
"""

from __future__ import annotations

from copy import deepcopy
import unicodedata


PLACES = frozenset(("双唇", "唇齿", "齿唇", "舌唇", "齿", "龈"))


def build(engine, rows: list[dict]) -> dict[str, dict]:
    """Return exact chart-symbol keys with independent full pose dictionaries.

    ``rows`` is the central generator's catalog projection, with ``symbol``,
    ``place`` and ``manner`` fields. Empty chart cells produce no preset. This
    helper neither changes engine settings nor reads/writes the user's library.
    """
    if engine.speaker != "JD2" or engine.geometry_method != "m10/r21":
        raise ValueError("Front starter poses require the male JD2/R21 model")

    indices = {name: index for index, name in enumerate(engine.names)}

    def native(name: str, **controls: float) -> dict:
        params = engine.preset(name).tolist()
        for key, value in controls.items():
            params[indices[key]] = float(value)
        return {
            "params": params,
            "lip_width": 1.0,
            "larynx_height": 0.0,
            "manual_root": False,
            "tongue_shape": [0.0] * 4,
            "lip_shape": [0.0] * 4,
            "f0": 120.0,
        }

    def edited(pose: dict, **controls: float) -> dict:
        result = deepcopy(pose)
        for key, value in controls.items():
            result["params"][indices[key]] = float(value)
        return result

    # The native /a/-context labial closure closes the rendered and acoustic
    # lips. Opening LD produces a narrow central slit or a wider approximant.
    bilabial_closed = native("ll-labial-closure(a)")
    bilabial_fricative = edited(bilabial_closed, LD=0.0)
    bilabial_approximant = edited(bilabial_closed, LD=0.2)
    bilabial_trill = edited(bilabial_closed, LD=-0.02)

    # R21 independent lower-lip contact is stronger than the upstream pose:
    # unmodified = seal; -0.15 cm = slit; -0.30 cm = approximant aperture.
    labiodental_closed = native("ll-dental-fricative(a)")
    labiodental_fricative = deepcopy(labiodental_closed)
    labiodental_fricative["lip_shape"][3] = -0.15
    labiodental_approximant = deepcopy(labiodental_closed)
    labiodental_approximant["lip_shape"][3] = -0.30
    labiodental_advanced_tap = deepcopy(labiodental_closed)
    labiodental_advanced_tap["lip_shape"][2] = 0.18

    # The tongue tip is brought to the upper incisors. Zero lateral bracing
    # allows a broad nonsibilant dental slit; TS3=.32 braces a sibilant groove.
    dental_closed = native("tt-dental-fricative(a)", TTY=-0.5, TS3=0.0)
    dental_fricative = native("tt-dental-fricative(a)", TTY=-0.7, TS3=0.0)
    dental_sibilant = native("tt-dental-fricative(a)", TTY=-0.7, TS3=0.32)
    dental_approximant = native("tt-dental-fricative(a)", TTY=-1.0, TS3=0.0)
    dental_trill = native("tt-dental-fricative(a)", TTY=-0.6, TS3=0.0)
    dental_lateral = native(
        "tt-alveolar-lateral(a)", TTX=5.1, TTY=-0.15, TS3=-0.6
    )
    dental_lateral_fricative = edited(dental_lateral, TS3=-0.35)

    alveolar_closed = native("tt-alveolar-closure(a)")
    alveolar_fricative = native("tt-alveolar-fricative(a)", TS3=0.32)
    alveolar_approximant = native(
        "tt-alveolar-fricative(a)", TTX=4.65, TTY=-0.65, TS3=0.0
    )
    alveolar_trill = edited(alveolar_closed, TTY=-0.45)
    alveolar_lateral = native("tt-alveolar-lateral(a)", TS3=-0.6)
    alveolar_lateral_fricative = edited(alveolar_lateral, TS3=-0.35)

    # Protrusion clears the upper-incisor front (x=5.37 cm); lowering the
    # upper lip creates the final anterior tongue-to-lip narrowing. This is
    # the one populated linguolabial cell in the current matrix (r-approx.).
    linguolabial_approximant = native(
        "tt-dental-fricative(a)",
        JA=-4.3, TTX=6.6, TTY=-1.3, TBX=4.7, TBY=-1.0, TS3=0.0,
    )
    linguolabial_approximant["lip_shape"][1] = -0.15

    closures = {
        "双唇": bilabial_closed,
        "唇齿": labiodental_closed,
        "齿": dental_closed,
        "龈": alveolar_closed,
    }
    fricatives = {
        "双唇": bilabial_fricative,
        "唇齿": labiodental_fricative,
        "齿": dental_fricative,
        "龈": alveolar_fricative,
    }
    approximants = {
        "双唇": bilabial_approximant,
        "唇齿": labiodental_approximant,
        "舌唇": linguolabial_approximant,
        "齿": dental_approximant,
        "龈": alveolar_approximant,
    }
    trills = {"双唇": bilabial_trill, "齿": dental_trill, "龈": alveolar_trill}
    laterals = {"齿": dental_lateral, "龈": alveolar_lateral}
    lateral_fricatives = {
        "齿": dental_lateral_fricative,
        "龈": alveolar_lateral_fricative,
    }

    # Clicks start with front AND posterior closure. The chamber stays open
    # between the seals. No pressure transient is inferred from this pose.
    bilabial_click = native(
        "tb-velar-closure(a)", LD=-0.9, TBY=2.0, TS1=0.0, TS2=0.0
    )
    dental_click = native(
        "tb-velar-closure(a)",
        TBX=0.0, TBY=2.0, TTX=5.1, TTY=-0.45, TS1=0.0, TS2=0.0, TS3=0.0,
    )
    lateral_click = native(
        "tb-velar-closure(a)",
        TCX=0.0, TBX=0.0, TBY=1.5, TTX=4.7557, TTY=-0.005,
        TS1=0.0, TS2=0.0, TS3=0.0,
    )
    clicks = {"ʘ": bilabial_click, "ǀ": dental_click, "ǁ": lateral_click}

    def source_for(symbol: str, manner: str) -> dict:
        decomposed = unicodedata.normalize("NFD", symbol)
        voiceless = (
            any(mark in decomposed for mark in ("\u0325", "\u030a"))
            or decomposed[0] in "ptfsθɸɬ"
            or manner in ("喷音", "啧音")
        )
        # Ordinary voicing refers to the speaker's modal shape. A source
        # calibrated for one sound keeps its own numbers.
        source = (dict(mode="custom", pressure_pa=800., opening_mm=1.2, posterior_gap_mm2=6.,
                       vibration=0., audition_gain_db=0.)
                  if voiceless else dict(mode="modal"))
        if not voiceless and manner in ("擦音", "边擦音"):
            # Keep vibration on. Match the driving flow to the slit or groove;
            # the lateral posture needs a smaller glottal gap for periodicity.
            opening, gap = (0.52, 6.)
            if symbol == "z":
                opening, gap = (0.85, 5.)
            elif symbol == "v":
                opening, gap = (0.90, 5.)
            elif manner == "边擦音":
                opening, gap = (0.25, 5.)
            source = dict(mode="custom", pressure_pa=1580., opening_mm=opening, posterior_gap_mm2=gap,
                          vibration=1., audition_gain_db=0.)
        if manner == "喷音":
            # Static adduction only. No closed-cavity compression is modeled.
            source.update(opening_mm=0.0, posterior_gap_mm2=0.0)
        return source

    presets = {}
    for row in rows:
        symbol, place, manner = row["symbol"], row["place"], row["manner"]
        if place not in PLACES:
            continue
        if manner in ("爆发音", "鼻音", "内爆音", "塞擦音", "边塞擦音"):
            pose = deepcopy(closures[place])
        elif manner == "擦音":
            pose = deepcopy(dental_sibilant if symbol in ("s̪", "z̪") else fricatives[place])
        elif manner == "近音":
            pose = deepcopy(approximants[place])
        elif manner == "颤音":
            pose = deepcopy(trills[place])
        elif manner == "拍音或闪音":
            if symbol == "ɺ":
                pose = deepcopy(alveolar_lateral)
            elif symbol == "ⱱ̟":
                pose = deepcopy(labiodental_advanced_tap)
            else:
                pose = deepcopy(closures[place])
        elif manner == "边近音":
            pose = deepcopy(laterals[place])
        elif manner == "边擦音":
            pose = deepcopy(lateral_fricatives[place])
        elif manner == "喷音":
            if symbol == "fʼ":
                pose = deepcopy(labiodental_fricative)
            elif symbol == "θʼ":
                pose = deepcopy(dental_fricative)
            elif symbol == "sʼ":
                pose = deepcopy(alveolar_fricative)
            elif symbol == "rʼ":
                pose = deepcopy(alveolar_trill)
            else:
                pose = deepcopy(closures[place])
        elif manner == "啧音":
            pose = deepcopy(clicks[symbol])
        else:
            raise ValueError(f"Unhandled front chart row: {place}/{manner}/{symbol}")

        if manner == "鼻音":
            pose["params"][indices["VO"]] = 0.5
        if manner == "内爆音":
            pose["larynx_height"] = -0.35
        elif manner == "喷音":
            pose["larynx_height"] = 0.35
        if symbol == "v":
            pose["lip_shape"][3] = -0.22
        elif symbol == "z":
            pose["params"][indices["TS3"]] = 0.35
        elif symbol in ("ɮ", "ɮ̪"):
            # Preserve tip contact and lower the sides. A raised blade changes
            # the area upstream of the lateral outlets. R21 still represents
            # the acoustic sections with a single equivalent area.
            pose["params"][indices["TS3"]] = -0.98 if symbol == "ɮ" else -0.83
            pose["params"][indices["TBY"]] += 2.0 if symbol == "ɮ" else 2.5
            pose["params"][indices["TCY"]] += 0.8
        pose["source"] = source_for(symbol, manner)
        presets[symbol] = pose

    return presets
