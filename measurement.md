# Measurement scope

## Included accounting

`decoder_layer_flops` estimates dense GQA/SwiGLU prefill arithmetic from sequence length and decoder dimensions, counting a multiply and an addition separately. It includes dense attention matrix products, attention projections, and gated MLP matrix products. It excludes normalization, softmax, positional operations, visual encoders, the language head, importance prediction, object selection, and generation after prefill. It is not a full-method FLOP measurement.

`cache_nbytes` counts the actual K/V tensor payload, including batch and beam dimensions. It supports legacy tuple caches and cache objects exposing `key_cache` and `value_cache`; other cache formats need explicit adaptation. A missing cache is reported as missing, not zero.

`InferenceMetrics` stores scalar statistics, not tensors. It is disabled by default. When integrating it privately, enable it, begin a sample, record each decoder layer in execution order using its actual post-selection input shape, record prefill and subsequent cache states, and end the sample. The public release contains no model integration code.

`summarize_inference_metrics` aggregates completed records. Rank records must share decoder configuration, layer counts, and measurement definitions. Means are weighted by completed sample counts; reported GPU peaks take the maximum across supplied rank records, not their sum. Callers must prevent duplicate distributed evaluation samples and define whether a collector sample represents one request or a batch.

## Units and limitations

- TFLOPs means operations divided by 10^12, not TFLOP/s.
- MB and GB use decimal units (10^6 and 10^9 bytes).
- Beam-expanded prefill FLOPs and non-expanded estimates are reported separately.
- Allocated and reserved memory are caller-provided values and have different meanings.
- No clock measurement, CUDA synchronization, warm-up, energy measurement, or device-memory sampling is performed by this utility.
- Synthetic tests validate arithmetic and bookkeeping, not accuracy on ScanQA or SQA3D and not a particular hardware speedup.

For performance experiments, disclose device, precision, batch size, beam count, output length, warm-up, synchronization, sample count, and whether preprocessing and online selection are included. Cached features or scores must be identified explicitly. A prefill estimate must not be described as raw-point-cloud-to-answer latency.
