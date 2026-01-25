import torch
from .base_strategy import ContextStrategy
from ..cache_manager import CacheManager
from ...utils.tensor_utils import cosine_similarity_matrix, select_and_sort

class MoCStrategy(ContextStrategy):
    def __init__(self):
        self.cache = CacheManager.get_instance()
        
    def select(self, history_images: torch.Tensor, context_size: int, **kwargs) -> torch.Tensor:
        """
        Implements Hybrid MoC:
        1. Context = [Contiguous Block (Recent)] + [Semantic Matches (Past)]
        2. Strictly sorted chronologically.
        """
        if history_images is None or history_images.shape[0] == 0:
            return torch.empty((0, 512, 512, 3)) 

        clip_vision = kwargs.get('clip_vision')
        contiguous_size = kwargs.get('contiguous_size', 4)
        total_frames = history_images.shape[0]
        
        # Pass-through if history fits context
        if total_frames <= context_size:
            return history_images
            
        # 1. Isolate the "Contiguous Block" (Recent frames)
        actual_contiguous_size = min(contiguous_size, total_frames)
        recent_block_start = total_frames - actual_contiguous_size
        recent_block = history_images[recent_block_start:]
        
        slots_remaining = context_size - actual_contiguous_size
        if slots_remaining <= 0 or recent_block_start <= 0:
            return recent_block
            
        # 2. MoC Selection on "Search Pool" (0 to recent_block_start)
        if clip_vision is None:
            # Fallback: Sliding window
            return history_images[-context_size:]

        def _encode_wrapper(imgs):
            # Standardize ComfyUI CLIPVision output to (B, D)
            return clip_vision.encode_image(imgs).reshape(imgs.shape[0], -1)

        full_embeds = self.cache.get_embeddings(history_images, _encode_wrapper)
        if full_embeds is None:
             return history_images[-context_size:]

        # Query: The very last frame (Visual State Proxy)
        query_embed = full_embeds[-1].unsqueeze(0)
        
        # Search Pool: Everything before the recent block
        search_pool_embeds = full_embeds[:recent_block_start]
        
        # Calculate Scores
        scores = cosine_similarity_matrix(query_embed, search_pool_embeds)
        
        # Top-K Retrieval
        k = min(slots_remaining, search_pool_embeds.shape[0])
        _, top_indices = torch.topk(scores, k)
        
        # 3. Merge & Return
        # Retrieve past frames and start them strictly sorted
        selected_distant_frames = select_and_sort(history_images, top_indices)
        
        return torch.cat([selected_distant_frames, recent_block], dim=0)
