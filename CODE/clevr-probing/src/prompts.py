"""Prompt zero-shot (solo CLIP e SigLIP). Ogni classe ha piu' template: si fa prompt ensembling."""
from .common import COLORS, MATERIALS, SHAPES, SIZES, TASKS

NUM_WORDS = {3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}


def _leftmost(values, article=False):
    a = "a " if article else ""
    return {v: [f"the leftmost object is {a}{v}.", f"a {v} object on the far left of the scene.",
                f"a 3D rendering where the leftmost shape is {a}{v}."] for v in values}


def class_prompts(task: str) -> dict:
    """Ritorna {classe: [prompt, ...]} nell'ordine di TASKS[task]."""
    if task == "count":
        out = {c: [f"a photo of {c} objects.", f"there are {NUM_WORDS[int(c)]} objects in the scene.",
                   f"a 3D rendering of {NUM_WORDS[int(c)]} shapes on a floor."] for c in TASKS[task]}
    elif task == "left_color":
        out = _leftmost(COLORS)
    elif task == "left_shape":
        out = {s: [f"the leftmost object is a {s}.", f"a {s} on the far left of the scene.",
                   f"a 3D rendering where the leftmost shape is a {s}."] for s in SHAPES}
    elif task == "left_size":
        out = _leftmost(SIZES)
    elif task == "left_material":
        out = {m: [f"the leftmost object is made of {m}.", f"a {m} object on the far left of the scene.",
                   f"a 3D rendering where the leftmost shape is made of {m}."] for m in MATERIALS}
    elif task == "red_blue_lr":
        other = {"left": "right", "right": "left"}
        out = {side: [f"the red object is to the {side} of the blue object.",
                      f"a red shape on the {side} and a blue shape on the {other[side]}.",
                      f"the blue object is to the {other[side]} of the red object."] for side in ["left", "right"]}
    elif task == "red_center_lr":
        out = {side: [f"the red object is on the {side} side of the image.", f"a red shape on the {side} of the scene.",
                      f"there is a red object to the {side}."] for side in ["left", "right"]}
    elif task == "has_red":
        out = {"yes": ["there is a red object in the scene.", "a 3D rendering with a red shape.",
                       "a photo containing a red object."],
               "no": ["there is no red object in the scene.", "a 3D rendering without any red shape.",
                      "a photo containing no red object."]}
    elif task == "has_cyl":
        out = {"yes": ["there is a cylinder in the scene.", "a 3D rendering with a cylinder.",
                       "a photo containing a cylinder."],
               "no": ["there is no cylinder in the scene.", "a 3D rendering without any cylinder.",
                      "a photo containing no cylinder."]}
    else:
        raise KeyError(task)
    return {c: out[c] for c in TASKS[task]}
