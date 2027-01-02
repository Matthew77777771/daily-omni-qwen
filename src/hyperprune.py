import torch
import torch.nn.functional as F


def distinctiveness(tokens):
    """Score each token as 1 - cosine similarity with the average token."""
    tokens = tokens.float()  # float32 for precision
    average = F.normalize(tokens.mean(dim=0), dim=-1)
    return 1 - F.normalize(tokens, dim=-1) @ average


def rescale(scores):
    """Rescale scores to between 0 and 1."""
    low, high = scores.min(), scores.max()
    return (scores - low) / (high - low + 1e-8)


def fixed_split(embeddings, video_index, audio_index, retention_ratio, min_audio = 0.0):
    """Keep the same fraction of video and of audio."""
    # Set audio floor but always leave 5% of tokens for the video
    num_tokens = round((len(video_index) + len(audio_index)) * retention_ratio)
    audio_floor = min(round(len(audio_index) * min_audio), round(num_tokens * 0.95))
    num_audio = max(audio_floor, round(len(audio_index) * retention_ratio))
    num_video = num_tokens - num_audio
    
    video_scores = distinctiveness(embeddings[video_index])
    audio_scores = distinctiveness(embeddings[audio_index])
    top_video = video_index[torch.topk(video_scores, num_video).indices]
    top_audio = audio_index[torch.topk(audio_scores, num_audio).indices]
    return torch.cat([top_video, top_audio])


def pooled_ranking(embeddings, video_index, audio_index, retention_ratio):
    """Video and audio compete for one shared budget."""
    # Rescale separately, because the two can have very different score ranges.
    video_scores = rescale(distinctiveness(embeddings[video_index]))
    audio_scores = rescale(distinctiveness(embeddings[audio_index]))

    # Combine the scores and indices, then take the top k overall.
    combined_scores = torch.cat([video_scores, audio_scores])
    combined_index = torch.cat([video_index, audio_index])
    num_tokens = round(len(combined_index) * retention_ratio)
    return combined_index[torch.topk(combined_scores, num_tokens).indices]


def add_text_tokens(embeddings, video_index, audio_index, chosen):
    """Return the chosen positions plus everything that isn't video or audio, in order."""
    keep = torch.ones(len(embeddings), dtype=torch.bool, device=embeddings.device)
    keep[video_index] = False
    keep[audio_index] = False
    keep[chosen] = True
    return keep.nonzero().flatten()


def select_keep_indices(embeddings, video_index, audio_index, retention_ratio, switch=0.10, min_audio=None):
    """Return the positions of all tokens to keep."""
    has_both = len(video_index) > 0 and len(audio_index) > 0
    # If a minimum audio share is chosen then fixed split is always used.
    if retention_ratio <= switch and has_both and min_audio is None:
        chosen = pooled_ranking(embeddings, video_index, audio_index, retention_ratio)
    else:
        chosen = fixed_split(embeddings, video_index, audio_index, retention_ratio, min_audio or 0.0)
    return add_text_tokens(embeddings, video_index, audio_index, chosen)


class HyperPrune:
    def __init__(self, thinker, retention_ratio, switch=0.10, min_audio=None):
        if not 0 < retention_ratio <= 1:
            raise ValueError("retention_ratio must be above 0 and at most 1.")
        self.thinker = thinker
        self.retention_ratio = retention_ratio
        self.switch = switch
        self.min_audio = min_audio
        self.config = thinker.config
        self._input_ids = None
        self.last_stats = None  # token counts for the most recent prompt, saved by testmodel.py

        thinker.register_forward_pre_hook(self._record_input_ids, with_kwargs=True)
        thinker.model.register_forward_pre_hook(self._prune, with_kwargs=True)

    def _record_input_ids(self, module, args, kwargs):
        self._input_ids = kwargs["input_ids"]

    def _prune(self, module, args, kwargs):
        if self._input_ids is None:
            raise RuntimeError("Input IDs not recorded.")

        # Embeddings going into the thinker with the audio and video already merged.
        embeddings = kwargs["inputs_embeds"]

        # The cache holds the tokens that have already been processed. If it's empty then the prompt is being read.
        cache = kwargs["past_key_values"]
        cache_size = cache.get_seq_length() if cache is not None else 0

        # generate() does not know that the prompt has been shortened, so we need to correct the cache positions and attention mask.
        if cache_size > 0:
            # Put the new token in the next free slot
            kwargs["cache_position"] = torch.arange(cache_size, cache_size + embeddings.shape[1], device=embeddings.device)
            # The attention mask still has the old prompt length so it is removed. It only marks padding and there is none.
            kwargs["attention_mask"] = None
            return args, kwargs


        # Identify video and audio token indices
        video_index = (self._input_ids[0] == self.config.video_token_id).nonzero().flatten()
        audio_index = (self._input_ids[0] == self.config.audio_token_id).nonzero().flatten()

        # Select indices to keep
        keep_indices = select_keep_indices(embeddings[0], video_index, audio_index, self.retention_ratio, self.switch, self.min_audio)

        # Record how many tokens were kept, so each question's result shows the before and after counts.
        kept_video = torch.isin(keep_indices, video_index).sum().item()
        kept_audio = torch.isin(keep_indices, audio_index).sum().item()
        num_av = len(video_index) + len(audio_index)
        self.last_stats = {
            "seq_before": embeddings.shape[1],
            "seq_after": len(keep_indices),
            "n_video": len(video_index),
            "n_audio": len(audio_index),
            "kept_video": kept_video,
            "kept_audio": kept_audio,
            "realised_retention": (kept_video + kept_audio) / num_av if num_av else None,
            "policy": "pooled" if self.retention_ratio <= self.switch and len(video_index) and len(audio_index) and self.min_audio is None else "fixed",
        }

        # Update kwargs to keep only the selected tokens
        kwargs["attention_mask"] = kwargs["attention_mask"][:, keep_indices]
        kwargs["position_ids"] = kwargs["position_ids"][..., keep_indices]
        kwargs["inputs_embeds"] = embeddings[:, keep_indices]
        kwargs["cache_position"] = torch.arange(len(keep_indices), device=embeddings.device)
        return args, kwargs