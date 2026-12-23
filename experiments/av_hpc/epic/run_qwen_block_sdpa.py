import runpy
import torch
import transformers
import torch.nn.functional as F

from pathlib import Path
from collections import defaultdict

from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import (
    Qwen2_5OmniAudioSdpaAttention
)

assert transformers.__version__ == "4.52.3"

def block_attention(q, k, v, boundaries):
    groups = defaultdict(list)

    assert boundaries[0] == 0
    assert boundaries[-1] == q.shape[0]

    for a, b in zip(boundaries[:-1], boundaries[1:]):
        assert b >= a
        if b > a:
            groups[b-a].append((a, b))

    output = torch.empty_like(q)

    for length, blocks in groups.items():
        for start in range(0, len(blocks), 32):
            batch = blocks[start:start+32]

            def pack(x):
                return torch.stack([
                    x[a:b] for a, b in batch
                ]).transpose(1, 2).contiguous()

            result = F.scaled_dot_product_attention(
                pack(q),
                pack(k),
                pack(v),
                dropout_p=0.0,
                is_causal=False
            ).transpose(1, 2)

            for i, (a, b) in enumerate(batch):
                output[a:b] = result[i]

    return output


# Numerical equivalence test
with torch.inference_mode():
    rng = torch.Generator(device="cuda")
    rng.manual_seed(42)

    q, k, v = [
        torch.randn(
            96, 4, 64,
            device="cuda",
            dtype=torch.bfloat16,
            generator=rng
        )
        for _ in range(3)
    ]

    boundaries = [0, 32, 64, 80, 96]

    mask = torch.zeros(
        1, 96, 96,
        device="cuda",
        dtype=torch.bool
    )

    for a, b in zip(boundaries[:-1], boundaries[1:]):
        mask[:, a:b, a:b] = True

    reference = F.scaled_dot_product_attention(
        q.transpose(0, 1),
        k.transpose(0, 1),
        v.transpose(0, 1),
        attn_mask=mask,
        dropout_p=0.0
    ).transpose(0, 1)

    optimized = block_attention(q, k, v, boundaries)

    torch.testing.assert_close(
        optimized.float(),
        reference.float(),
        atol=0.02,
        rtol=0.03
    )

    print("=== NUMERICAL TEST PASSED ===", flush=True)

del q, k, v, mask, reference, optimized
torch.cuda.empty_cache()

original_forward = Qwen2_5OmniAudioSdpaAttention.forward
announced = False

def optimized_forward(self, hidden_states, cu_seqlens=None):
    global announced

    if self.training or cu_seqlens is None:
        return original_forward(
            self, hidden_states, cu_seqlens
        )

    if not announced:
        print("=== BLOCK SDPA ACTIVE ===", flush=True)
        announced = True

    seq_length = hidden_states.shape[0]

    q = self.q_proj(hidden_states).reshape(
        seq_length, self.num_heads, -1
    )
    k = self.k_proj(hidden_states).reshape(
        seq_length, self.num_heads, -1
    )
    v = self.v_proj(hidden_states).reshape(
        seq_length, self.num_heads, -1
    )

    boundaries = cu_seqlens.detach().cpu().tolist()

    output = block_attention(q, k, v, boundaries)

    return self.out_proj(
        output.reshape(seq_length, self.embed_dim)
    )

Qwen2_5OmniAudioSdpaAttention.forward = optimized_forward

print("=== MEMORY OPTIMIZATION ENABLED ===", flush=True)
print("Audio truncation: None", flush=True)

runpy.run_path(
    str(Path(__file__).resolve().parent / "run_qwen_dataset.py"),
    run_name="__main__"
)
