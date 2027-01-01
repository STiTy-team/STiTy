"""Cuts the voice model so that one step can be computed without its second half.

The shipped file computes every step twice, with and without text, and mixes the two. The cut file takes
both halves as one batch, so the last step can leave the second one out. usage: python -m core.components.tts.split_model
"""
from pathlib import Path

import numpy as np

from .supertonic import DEFAULT_SUPERTONIC_DIR, NO_TEXT, SHIPPED_STEP, SPLIT_STEP

P = "/vector_estimator/"
MASKER = "vector_estimator.tts.ttl.uncond_masker."
INPUTS = {
    P + "Tile_1_output_0": ("noisy", ["batch", 144, "length"]),
    P + "Tile_3_output_0": ("latent_mask", ["batch", 1, "length"]),
    P + "Tile_4_output_0": ("text_mask", ["batch", 1, "letters"]),
    P + "Tile_2_output_0": ("time", ["batch", 1, 1]),
    P + "Concat_5_output_0": ("text", ["batch", 256, "letters"]),
    P + "Concat_6_output_0": ("style_key", ["batch", 50, 256]),
    P + "Concat_7_output_0": ("style_value", ["batch", 50, 256]),
}
OUTPUT = P + "vector_field/proj_out/Mul_output_0"


def split(model_dir: Path) -> None:
    import onnx
    from onnx import helper, numpy_helper

    model = onnx.load(str(model_dir / SHIPPED_STEP))
    values = {i.name: i for i in model.graph.initializer}
    values |= {n.output[0]: n.attribute[0].t for n in model.graph.node if n.op_type == "Constant"}
    made_by = {output: node for node in model.graph.node for output in node.output}

    needed, waiting = set(), [OUTPUT]
    while waiting:
        name = waiting.pop()
        if name in INPUTS or name not in made_by or name in needed:
            continue
        needed.add(name)
        waiting += made_by[name].input
    nodes = [node for node in model.graph.node if needed & set(node.output)]

    names = {old: new for old, (new, _) in INPUTS.items()} | {OUTPUT: "direction"}
    for node in nodes:
        node.input[:] = [names.get(name, name) for name in node.input]
        node.output[:] = [names.get(name, name) for name in node.output]
    used = {name for node in nodes for name in node.input}

    def port(name: str, shape: list):
        return helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape)

    graph = helper.make_graph(
        nodes,
        "voice_step",
        [port(name, shape) for name, shape in INPUTS.values()],
        [port("direction", ["batch", 144, "length"])],
        [i for i in model.graph.initializer if i.name in used],
    )
    cut = helper.make_model(graph, opset_imports=model.opset_import, ir_version=model.ir_version)

    def value(name: str, shape: tuple) -> np.ndarray:
        return numpy_helper.to_array(values[name]).reshape(shape)

    np.savez(
        model_dir / NO_TEXT,
        style_key=value(P + "Expand_output_0", (1, 50, 256)),
        no_style_key=value(MASKER + "style_key_special_token", (1, 50, 256)),
        no_style_value=value(MASKER + "style_value_special_token", (1, 50, 256)),
        no_text=value(MASKER + "text_special_token", (1, 256, 1)),
    )
    unfinished = model_dir / (SPLIT_STEP + ".part")
    onnx.save(cut, str(unfinished))
    unfinished.replace(model_dir / SPLIT_STEP)


if __name__ == "__main__":
    split(DEFAULT_SUPERTONIC_DIR)
    print(f"written: {DEFAULT_SUPERTONIC_DIR / SPLIT_STEP}")
