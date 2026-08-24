from copy import deepcopy
from typing import List, Sequence

from transformers import AutoModelForCausalLM


def cut_layers(
    teacher_model: AutoModelForCausalLM,
    layers_to_cut: List[int],
) -> AutoModelForCausalLM:
    """
    Remove ``layers_to_cut`` from the teacher model to initialize the student.

    Args:
        teacher_model: The teacher model from which layers will be cut.
        layers_to_cut: Layer indices to remove from the teacher model.

    Returns:
        The pruned model, with layer indices and config renumbered.
    """
    model_copy = deepcopy(teacher_model)
    model_copy.load_state_dict(model_copy.state_dict(), strict=False)

    for layer_idx in sorted(layers_to_cut, reverse=True):
        del model_copy.model.layers[layer_idx]

    return postprocess_intermediate_model(model_copy)


def reload_student_model(
    student_model: AutoModelForCausalLM,
    teacher_model: AutoModelForCausalLM,
    layers_to_cut: List[int],
) -> AutoModelForCausalLM:
    """
    Rebuild the student from the teacher's architecture and load the student weights.

    Needed because a pruned model loaded through the HF autoclasses does not
    round-trip cleanly; cutting layers from the teacher reproduces the exact
    module structure the student weights expect.

    Args:
        student_model: The student whose weights are loaded into the rebuilt model.
        teacher_model: The teacher providing the architecture.
        layers_to_cut: Layer indices cut from the teacher to form the student.

    Returns:
        The rebuilt student model.
    """
    model = cut_layers(teacher_model, layers_to_cut)
    model.load_state_dict(student_model.state_dict(), strict=True)
    return model


def get_layer_cutoffs(
    all_layers_to_keep: Sequence[int],
    k: int,
    patch_from_last: bool = True,
) -> tuple[int, int]:
    """
    Find where the student and teacher layer stacks meet when patching k layers.

    Only student layers whose corresponding teacher block spans more than one
    teacher layer are patchable, since patching a one-to-one layer would be a
    no-op.

    Args:
        all_layers_to_keep: Teacher layer indices kept when initializing the student.
        k: Number of student layers to patch.
        patch_from_last: If True, patch from the last layers, else from the first.

    Returns:
        ``(student_layer_index, teacher_layer_index)`` cutoffs for patching.
    """
    patchable_teacher_layers: List[int] = []
    patchable_student_layers: List[int] = []

    if not patch_from_last:
        for i, layer in enumerate(all_layers_to_keep[:-1]):
            if all_layers_to_keep[i + 1] - layer > 1:
                patchable_teacher_layers.append(layer)
                patchable_student_layers.append(i)
        if k >= len(patchable_student_layers):
            # Assumes the teacher's last layer is kept in the student.
            return len(all_layers_to_keep), all_layers_to_keep[-1] + 1
        return patchable_student_layers[k], patchable_teacher_layers[k]

    for i, layer in enumerate(all_layers_to_keep[1:]):
        if layer - all_layers_to_keep[i] > 1:
            patchable_teacher_layers.append(layer)
            patchable_student_layers.append(i + 1)
    if (k + 1) > len(patchable_student_layers):
        return 0, 0
    return patchable_student_layers[-(k + 1)], patchable_teacher_layers[-(k + 1)]


def get_teacher_blocks(
    copied_teacher_layers: Sequence[int],
    num_teacher_layers: int,
) -> List[List[int]]:
    """
    Return the teacher-layer block each student layer stands in for.

    Student layer ``i`` is initialized from ``copied_teacher_layers[i]`` and
    covers teacher layers up to (but excluding) the next copied layer; the final
    student layer's block extends to ``num_teacher_layers``.
    """
    blocks: List[List[int]] = []
    for i, start in enumerate(copied_teacher_layers):
        end = (
            copied_teacher_layers[i + 1]
            if i + 1 < len(copied_teacher_layers)
            else num_teacher_layers
        )
        blocks.append(list(range(start, end)))
    return blocks


def set_layer_idx_recursive(block, idx: int, attr: str = "layer_idx") -> None:
    """Set ``attr`` to ``idx`` on ``block`` and all of its submodules."""
    setattr(block, attr, idx)
    block.apply(lambda m: setattr(m, attr, idx))


def postprocess_intermediate_model(
    model: AutoModelForCausalLM,
) -> AutoModelForCausalLM:
    """Renumber layer indices and truncate config fields to the model's real depth."""
    model.config.num_hidden_layers = len(model.model.layers)
    if getattr(model.config, "layer_types", None) is not None:
        model.config.layer_types = model.config.layer_types[
            : model.config.num_hidden_layers
        ]
    for i, block in enumerate(model.model.layers):
        set_layer_idx_recursive(block, i)
    return model
