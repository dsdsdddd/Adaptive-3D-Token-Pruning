"""Scalar-only inference accounting; no tensors or model outputs are retained."""


def decoder_layer_flops(length, config):
    """Dense GQA/SwiGLU prefill estimate, counting multiply and add separately."""
    d = int(config.hidden_size)
    m = int(config.intermediate_size)
    query_heads = int(config.num_attention_heads)
    kv_heads = int(getattr(config, "num_key_value_heads", query_heads))
    if d % query_heads:
        raise ValueError("Hidden size must be divisible by the number of query heads")
    d_kv = kv_heads * (d // query_heads)
    n = int(length)
    return 4 * n * d * d + 4 * n * d * d_kv + 4 * n * n * d + 6 * n * d * m


def cache_nbytes(cache):
    """K/V tensor payload bytes, including the actual batch/beam dimension."""
    if cache is None:
        return None
    if hasattr(cache, "key_cache") and hasattr(cache, "value_cache"):
        layers = zip(cache.key_cache, cache.value_cache)
    elif isinstance(cache, (tuple, list)):
        layers = cache
    else:
        raise TypeError("Unsupported KV cache format for inference metrics")
    total = 0
    for layer in layers:
        for tensor in layer[:2]:
            total += int(tensor.numel()) * int(tensor.element_size())
    return total


class InferenceMetrics:
    def __init__(self, config):
        self.config = config
        self.enabled = False
        self.current = None
        self.samples = 0
        self.prefill_flops_sum = 0
        self.prefill_flops_with_beams_sum = 0
        self.prefill_kv_bytes_sum = 0
        self.prefill_kv_samples = 0
        self.peak_kv_bytes_sum = 0
        self.peak_kv_bytes_max = 0
        self.kv_samples = 0
        self.layer_token_sums = [0] * int(config.num_hidden_layers)
        self.prefill_batch_sizes = set()

    @property
    def active(self):
        return self.current is not None

    @property
    def wants_prefill(self):
        return self.active and not self.current["prefill_done"]

    def begin_sample(self):
        if not self.enabled:
            return
        if self.active:
            raise RuntimeError("Previous inference metrics sample was not finished")
        self.current = dict(
            prefill_done=False, lengths=[], flops=0, batched_flops=0,
            prefill_kv=None, peak_kv=None,
        )

    def record_prefill_layer(self, layer_idx, shape):
        if not self.wants_prefill:
            return
        if layer_idx != len(self.current["lengths"]):
            raise RuntimeError("Prefill layers must be recorded once in execution order")
        batch, length, _ = shape
        flops = decoder_layer_flops(length, self.config)
        self.current["lengths"].append(int(length))
        self.current["flops"] += flops
        self.current["batched_flops"] += int(batch) * flops
        self.prefill_batch_sizes.add(int(batch))

    def record_forward_cache(self, cache, is_prefill):
        if not self.active:
            return
        size = cache_nbytes(cache)
        if is_prefill:
            self.current["prefill_done"] = True
            self.current["prefill_kv"] = size
        if size is not None:
            previous = self.current["peak_kv"]
            self.current["peak_kv"] = size if previous is None else max(previous, size)

    def end_sample(self):
        if not self.active:
            return
        sample = self.current
        if not sample["prefill_done"] or len(sample["lengths"]) != len(self.layer_token_sums):
            raise RuntimeError("Incomplete LLM prefill statistics; check the profiling integration")
        self.samples += 1
        self.prefill_flops_sum += sample["flops"]
        self.prefill_flops_with_beams_sum += sample["batched_flops"]
        for idx, length in enumerate(sample["lengths"]):
            self.layer_token_sums[idx] += length
        if sample["prefill_kv"] is not None:
            self.prefill_kv_samples += 1
            self.prefill_kv_bytes_sum += sample["prefill_kv"]
        if sample["peak_kv"] is not None:
            self.kv_samples += 1
            self.peak_kv_bytes_sum += sample["peak_kv"]
            self.peak_kv_bytes_max = max(self.peak_kv_bytes_max, sample["peak_kv"])
        self.current = None

    def rank_record(self, rank, peak_allocated_bytes=None, peak_reserved_bytes=None):
        return dict(
            rank=rank, samples=self.samples,
            prefill_flops_sum=self.prefill_flops_sum,
            prefill_flops_with_beams_sum=self.prefill_flops_with_beams_sum,
            prefill_kv_bytes_sum=self.prefill_kv_bytes_sum,
            prefill_kv_samples=self.prefill_kv_samples,
            peak_kv_bytes_sum=self.peak_kv_bytes_sum,
            peak_kv_bytes_max=self.peak_kv_bytes_max,
            kv_samples=self.kv_samples,
            layer_token_sums=list(self.layer_token_sums),
            prefill_batch_sizes=sorted(self.prefill_batch_sizes),
            peak_allocated_bytes=peak_allocated_bytes,
            peak_reserved_bytes=peak_reserved_bytes,
        )


def summarize_inference_metrics(records):
    samples = sum(r["samples"] for r in records)
    prefill_kv_samples = sum(r["prefill_kv_samples"] for r in records)
    kv_samples = sum(r["kv_samples"] for r in records)

    def mean(key, count, scale):
        return sum(r[key] for r in records) / count / scale if count else None

    def peak(key, scale):
        values = [r[key] for r in records if r[key] is not None]
        return max(values) / scale if values else None

    return dict(
        samples=samples,
        LLM_PREFILL_TFLOPS=mean("prefill_flops_sum", samples, 1e12),
        LLM_PREFILL_TFLOPS_WITH_BEAMS=mean("prefill_flops_with_beams_sum", samples, 1e12),
        PREFILL_KV_MB=mean("prefill_kv_bytes_sum", prefill_kv_samples, 1e6),
        AVG_PEAK_KV_MB=mean("peak_kv_bytes_sum", kv_samples, 1e6),
        PEAK_KV_MB=peak("peak_kv_bytes_max", 1e6) if kv_samples else None,
        PEAK_ALLOCATED_GB=peak("peak_allocated_bytes", 1e9),
        PEAK_RESERVED_GB=peak("peak_reserved_bytes", 1e9),
        prefill_kv_samples=prefill_kv_samples,
        kv_samples=kv_samples,
        avg_prefill_tokens_by_layer=[
            sum(r["layer_token_sums"][idx] for r in records) / samples
            for idx in range(len(records[0]["layer_token_sums"]))
        ] if samples else [],
        prefill_batch_sizes=sorted({b for r in records for b in r["prefill_batch_sizes"]}),
        per_rank=records,
    )
