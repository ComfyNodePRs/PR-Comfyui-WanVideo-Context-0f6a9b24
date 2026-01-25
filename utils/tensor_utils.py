import torch

def safe_slice(tensor: torch.Tensor, start_idx: int, end_idx: int) -> torch.Tensor:
    if tensor is None:
        return torch.empty(0)
    
    total_len = tensor.shape[0]
    start = max(0, min(start_idx, total_len))
    end = max(0, min(end_idx, total_len))
    
    if start >= end:
        return torch.empty((0, *tensor.shape[1:]), dtype=tensor.dtype, device=tensor.device)
        
    return tensor[start:end]

def cosine_similarity_matrix(query_embedding: torch.Tensor, key_embeddings: torch.Tensor) -> torch.Tensor:
    """
    Computes cosine similarity between a single query (1, D) and keys (N, D).
    """
    eps = 1e-8
    query_norm = query_embedding / (query_embedding.norm(dim=1, keepdim=True) + eps)
    keys_norm = key_embeddings / (key_embeddings.norm(dim=1, keepdim=True) + eps)
    return torch.mm(query_norm, keys_norm.transpose(0, 1)).squeeze(0)

def select_and_sort(history_tensor: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """
    Selects frames by index and strictly sorts them to maintain temporal causality.
    """
    if isinstance(indices, list):
        indices = torch.tensor(indices, device=history_tensor.device)
    
    sorted_indices, _ = torch.sort(indices)
    return torch.index_select(history_tensor, 0, sorted_indices)
