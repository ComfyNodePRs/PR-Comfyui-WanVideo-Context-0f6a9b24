import torch
from ..core.selector_factory import SelectorFactory

class WanVideoContextSelector:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "selection_mode": (["contiguous", "moc"], {"default": "contiguous"}),
                "context_size": ("INT", {"default": 16, "min": 1, "max": 128}),
            },
            "optional": {
                "clip_vision": ("CLIP_VISION",),
                "contiguous_size": ("INT", {"default": 4, "min": 0, "max": 32, "tooltip": "Recent frames to preserve"}),
                "current_prompt": ("STRING", {"multiline": True}),
                "clip": ("CLIP",),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("context_images",)
    FUNCTION = "select_context"
    CATEGORY = "WanVideo/Context"

    def select_context(self, images, selection_mode, context_size, clip_vision=None, contiguous_size=4, current_prompt=None, clip=None):
        if images is None:
            return (torch.zeros((1, 512, 512, 3)),)

        strategy = SelectorFactory.get_strategy(selection_mode)
        
        selected_frames = strategy.select(
            history_images=images, 
            context_size=context_size, 
            clip_vision=clip_vision,
            contiguous_size=contiguous_size,
            current_prompt=current_prompt,
            clip=clip
        )
        
        return (selected_frames,)
