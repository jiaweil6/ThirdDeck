# Stage 2 masks: each djmix clip is 12 s of A, the transition G, then 12 s of B (Lehao's metadata.json gives G's
# times). SA3's trainer draws random inpainting masks; we replace that with a mask over G only, so the context is
# given and the flow-matching loss covers just G.
#
# Lives in its own module so dill pickles metadata_fn by reference, and the dataloader workers (forked) share TABLE.

import json
import math
from pathlib import Path

import torch

from thirddeck.data.clips import DEFAULT_PROMPT

TABLE = {}          # audio file name -> (G start, G end, clip duration) in seconds
BATCH = None        # G times of the batch in training_step, None outside it
LATENT_RATE = None  # latent frames per second
_original_mask = None


def load_table(metadata_path, names, min_g, max_g, max_duration, heldout_files=()):
    """Fill TABLE with the clips in names whose G and duration fit. Returns the kept file names.

    Clips that play a song from any of heldout_files (the FAD and realism references) are dropped too, so no
    reference song is trained on.
    """
    names = set(names)
    with open(metadata_path) as file:
        meta = json.load(file)
    songs = lambda row: {row["tracks"]["prev"]["id"], row["tracks"]["next"]["id"]}
    heldout_files = set(heldout_files)
    heldout_songs = set().union(*[songs(row) for row in meta if row["audio_file"] in heldout_files])
    for row in meta:
        if row["audio_file"] not in names or songs(row) & heldout_songs:
            continue
        g = row["segments"]["G"]
        start, end = g["clip_start_seconds"], g["clip_end_seconds"]
        if min_g <= end - start <= max_g and row["duration_seconds"] <= max_duration:
            TABLE[row["audio_file"]] = (start, end, row["duration_seconds"])
    return sorted(TABLE)


def metadata_fn(info, audio):
    """custom_metadata_fn for SA3's SampleDataset: same prompt as our inference, plus G's times."""
    times = TABLE.get(Path(info["path"]).name)
    # clips are no longer than the training duration, so nothing should be cropped
    if times is None or info["timestamps"][0] != 0:
        return {"__reject__": True}
    return {"prompt": DEFAULT_PROMPT, "g_start_sec": times[0], "g_end_sec": times[1]}


def transition_mask(sequence, padding_masks, mask_padding=False, **kwargs):
    """Stands in for SA3's random_inpaint_mask: 0 over G (generate), 1 on the context (given)."""
    if BATCH is None:
        return _original_mask(sequence, padding_masks=padding_masks, mask_padding=mask_padding, **kwargs)
    b, _, length = sequence.shape
    mask = torch.ones((b, 1, length), device=sequence.device, dtype=torch.float32)
    for i, (start, end) in enumerate(BATCH):
        mask[i, :, max(0, math.floor(start * LATENT_RATE)):min(length, math.ceil(end * LATENT_RATE))] = 0
        if mask_padding:
            # same as SA3: padding isn't context
            real = int((padding_masks[i] == 1).sum().item())
            mask[i, :, real:] = 0
    return sequence * mask, mask


def install(diffusion_module):
    """Swap the trainer's mask function for ours."""
    global _original_mask
    _original_mask = diffusion_module.random_inpaint_mask
    diffusion_module.random_inpaint_mask = transition_mask
