# Vulkan FlashAttention diagnostic trace

Set `GGML_VK_FA_TRACE=1` for a diagnostic process. Leave it unset for normal
work. For `llama-bench`, also set `--verbose` so the benchmark forwards backend logs.

The trace records:

- Vulkan queue creation, device/queue family selection, and whether a submit
  used a transfer-only queue.
- FlashAttention plans, including query and KV lengths, head geometry, data
  types, tile choice, masking and split-K.
- Main and split-K reduction dispatch sizes and the Vulkan workgroup limits
  check. This reports facts and does not alter dispatch sizes or replace the
  existing validation.
- Host-side submit entry/return and fence wait entry/completion, separately.
  A submit return is not evidence that the GPU completed the work. A slow
  fence notice is not a timeout or a recovery action.

Plan, dispatch and submit logs are sampled and bounded by event class.
Vulkan submit/fence errors remain visible outside the sampling window. Values
are geometry and timing metadata; tensor names, contents and GPU pointers
are not recorded by the new trace. Host monotonic timestamps can be compared
with OS-side trace timestamps on the same boot. Event IDs are independent
within each event class, not hardware job IDs.

Compare runs with the same artifact, device, prompt size and physical batch.
Use a dedicated bounded run: logging can change scheduling and may mask a
timing-dependent failure. No shader, validation layer, sync setting or
kernel driver change is needed to collect this trace.
