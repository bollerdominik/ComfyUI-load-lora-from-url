import torch

from .load_video_lora_url_node import LoraDownloadManagerBase

# ComfyUI modules are imported inside the functions, so this file also loads on
# servers with an older ComfyUI that never run the H3 node.

MAX_LORAS = 10
CHUNK_TOKENS = 4096  # tokens processed at once, keeps the extra VRAM small


class RuntimeLora:
    """Replaces a layer's forward: runs the layer, then adds the LoRA's effect.

    The LoRA stays in RAM and is copied to the GPU per call, so it needs no
    permanent VRAM.
    """

    def __init__(self, original_forward, up, down):
        self.original_forward = original_forward
        self.up = up
        self.down = down

    def __call__(self, x, *args, **kwargs):
        from comfy.model_management import cast_to_device

        out = self.original_forward(x, *args, **kwargs)
        up = cast_to_device(self.up, x.device, x.dtype)
        down = cast_to_device(self.down, x.device, x.dtype)
        # MiniMax H3 packs its tokens along dim 0
        for start in range(0, x.shape[0], CHUNK_TOKENS):
            part = slice(start, start + CHUNK_TOKENS)
            hidden = torch.nn.functional.linear(x[part], down)
            out[part] += torch.nn.functional.linear(hidden, up)
        return out


def is_plain_lora(patch):
    """True for a normal up/down LoRA pair (no LoKr, DoRA, conv, ...)"""
    from comfy.weight_adapter import LoRAAdapter

    return (
        isinstance(patch, LoRAAdapter)
        and patch.weights[0].ndim == 2
        and patch.weights[1].ndim == 2
        and all(extra is None for extra in patch.weights[3:6])
    )


def apply_h3_lora(model, lora_path, strength):
    """Apply a LoRA to a compressed (int8/w6a8) model without changing its weights.

    Merging into compressed weights rounds small LoRAs away. Layers that are not
    compressed are merged the normal way, since that is exact enough there.
    """
    import comfy.lora
    import comfy.lora_convert
    import comfy.utils
    from comfy.quant_ops import QuantizedTensor

    lora = comfy.lora_convert.convert_lora(comfy.utils.load_torch_file(lora_path, safe_load=True))
    patches = comfy.lora.load_lora(lora, comfy.lora.model_lora_keys_unet(model.model, {}))
    if not patches:
        raise RuntimeError(f"LoRA {lora_path} does not match any layer of this model")

    model = model.clone()
    merge = {}
    runtime_count = 0
    for key, patch in patches.items():
        layer = key[:-len(".weight")] if isinstance(key, str) and key.endswith(".weight") else None
        weight = model.get_model_object(layer).weight if layer and is_plain_lora(patch) else None
        if not isinstance(weight, QuantizedTensor):
            merge[key] = patch
            continue

        up, down, alpha = patch.weights[:3]
        if (up.shape[0], down.shape[1]) != tuple(weight.shape):
            raise RuntimeError(f"LoRA {lora_path} was made for a different model: wrong size for {layer}")
        scale = strength * (alpha / down.shape[0] if alpha is not None else 1.0)

        # get_model_object returns an already patched forward, so LoRAs stack
        forward = model.get_model_object(f"{layer}.forward")
        model.add_object_patch(f"{layer}.forward", RuntimeLora(forward, up.float() * scale, down))
        # mlp.fc2 normally runs in a fused kernel that skips forward
        model.add_object_patch(f"{layer}.comfy_force_forward", True)
        runtime_count += 1

    merged = model.add_patches(merge, strength) if merge else []
    print(f"Applied H3 LoRA {lora_path} with strength {strength}: "
          f"{runtime_count} layers at runtime, {len(merged)} merged")
    return model


class LoadH3LoraByUrlOrPath(LoraDownloadManagerBase):
    @classmethod
    def INPUT_TYPES(s):
        inputs = {
            "required": {
                "model": ("MODEL",),
                "toggle": ("BOOLEAN", {"default": True, "label_on": "enabled", "label_off": "disabled"}),
                "num_loras": ("INT", {"default": 1, "min": 1, "max": MAX_LORAS, "step": 1}),
            },
            "optional": {},
        }
        for i in range(1, MAX_LORAS + 1):
            inputs["optional"][f"lora_{i}_url"] = ("STRING", {
                "default": "", "multiline": True, "dynamicPrompts": False,
            })
            inputs["optional"][f"lora_{i}_strength_model"] = ("FLOAT", {
                "default": 1.0, "min": -10.0, "max": 10.0, "step": 0.01,
            })
        return inputs

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("MODEL",)
    FUNCTION = "load_and_apply_loras"
    CATEGORY = "EasyUse/Loaders/Video"

    def load_and_apply_loras(self, model, toggle, num_loras, **kwargs):
        import folder_paths

        if not toggle:
            return (model,)

        for i in range(1, num_loras + 1):
            url = kwargs.get(f"lora_{i}_url", "").strip()
            strength = float(kwargs.get(f"lora_{i}_strength_model", 1.0))
            if not url or strength == 0.0:
                continue

            self._manage_disk_space()
            lora_name = self.download_lora(url)
            lora_path = folder_paths.get_full_path_or_raise("loras", lora_name)
            model = apply_h3_lora(model, lora_path, strength)

        return (model,)
