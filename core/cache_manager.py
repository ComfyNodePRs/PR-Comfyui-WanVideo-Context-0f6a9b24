import torch
from typing import List, Optional, Callable

class CacheManager:
    _instance: Optional['CacheManager'] = None
    
    def __init__(self):
        self.embedding_cache: List[torch.Tensor] = []
        
    @classmethod
    def get_instance(cls) -> 'CacheManager':
        if cls._instance is None:
            cls._instance = CacheManager()
        return cls._instance
        
    def clear(self) -> None:
        self.embedding_cache = []
        
    def get_embeddings(self, images: torch.Tensor, encoder: Callable[[torch.Tensor], torch.Tensor], start_index: int = 0) -> Optional[torch.Tensor]:
        total_input_frames = images.shape[0]
        cache_len = len(self.embedding_cache)
        
        # Auto-reset if input sequence appears to have restarted (input smaller than cache)
        if start_index == 0 and total_input_frames < cache_len:
            self.clear()
            cache_len = 0

        # Calculate range needed
        needed_end = start_index + total_input_frames
        
        # Check if we need to compute new embeddings
        # We process starting from the end of the current cache, or the start of input, whichever is later
        compute_start_global = max(cache_len, start_index)
        
        # Input tensor slicing relative to start_index
        tensor_offset = compute_start_global - start_index
        
        if tensor_offset < total_input_frames:
            new_frames = images[tensor_offset:]
            
            with torch.no_grad():
                batch_size = 8
                for i in range(0, new_frames.shape[0], batch_size):
                    batch = new_frames[i : i + batch_size]
                    batch_embeds = encoder(batch)
                    
                    for j in range(batch_embeds.shape[0]):
                        self.embedding_cache.append(batch_embeds[j].unsqueeze(0))
                            
        # Slice cache for return
        subset = self.embedding_cache[start_index : needed_end]
        return torch.cat(subset, dim=0) if subset else None
