"""Ascend DSA cache: MXFP4 latent, E8M0 scales, then untouched BF16 RoPE."""

from functools import lru_cache

import torch

BLOCK = 32


def row_bytes(rank, rope_dim):
    return rank // 2 + rank // BLOCK + 2 * rope_dim


def pack(latent, rope):
    import torch_npu

    rank = latent.shape[-1]
    data, scales = torch_npu.npu_dynamic_mx_quant(
        latent.reshape(-1, rank).contiguous(),
        dst_type=torch_npu.float4_e2m1fn_x2,
        block_size=BLOCK,
    )
    rows = data.shape[0]
    return torch.cat(
        (
            data.view(torch.uint8),
            scales.view(torch.uint8).reshape(rows, rank // BLOCK),
            rope.contiguous().view(torch.uint8).reshape(rows, -1),
        ),
        dim=-1,
    )


@lru_cache
def _pairs(device):
    # The low nibble encodes the first value.
    values = [0, 0.5, 1, 1.5, 2, 3, 4, 6]
    values += [-x for x in values]
    return torch.tensor(
        [[lo, hi] for hi in values for lo in values],
        dtype=torch.bfloat16,
        device=device,
    )


def unpack(records, rank):
    end = rank // 2
    offset = end + rank // BLOCK
    data = records[..., :end]
    if records.device.type == "npu":
        import torch_npu

        scales = records[..., end:offset].contiguous().view(-1, rank // (2 * BLOCK), 2)
        latent = torch_npu.npu_anti_mx_quant(
            data.contiguous().view(-1, end),
            scales,
            src_type=torch_npu.float4_e2m1fn_x2,
            dst_type=torch.bfloat16,
        )
        return latent.view(*records.shape[:-1], rank), records[..., offset:].view(
            torch.bfloat16
        )
    scales = records[..., end:offset].to(torch.int16)
    # E8M0 shares BF16's exponent bias and has no mantissa.
    scales = (scales * 128).view(torch.bfloat16)
    pairs = _pairs(records.device).index_select(0, data.reshape(-1).int())
    latent = pairs.view(*scales.shape, BLOCK) * scales.unsqueeze(-1)
    return latent.flatten(-2), records[..., offset:].view(torch.bfloat16)


def sparse_attention(q, q_rope, cache, indices, table, q_ends, lengths, scaling):
    """Gather only visible top-k rows, bounding scratch space during prefill."""
    tokens, _, rank = q.shape
    page = cache.shape[1]
    rows = cache.view(-1, cache.shape[-1])
    pos = torch.arange(tokens, device=q.device, dtype=torch.int32)
    ends = q_ends.to(q.device, torch.int32)
    batch = torch.searchsorted(ends, pos, right=True).clamp_max(ends.numel() - 1)
    prefix = lengths.to(q.device, torch.int32) - ends
    limit = prefix.index_select(0, batch) + pos + 1
    # Flatten the two-dimensional page lookup to avoid broadcast Index on AI CPU.
    page_table = table.flatten()
    offsets = batch.int() * table.shape[1]
    output = torch.empty_like(q)
    for start in range(0, tokens, 64):
        chunk = slice(start, start + 64)
        idx = indices[chunk].reshape(-1, indices.shape[-1])
        valid = (idx >= 0) & (idx < limit[chunk, None])
        idx = idx.masked_fill(~valid, 0)
        page_ids = offsets[chunk, None] + idx // page
        blocks = page_table.index_select(0, page_ids.flatten()).view_as(idx)
        slots = (blocks * page + idx % page).masked_fill(~valid, 0)
        records = rows.index_select(0, slots.flatten()).view(*slots.shape, -1)
        kv, rope = unpack(records, rank)
        kv.masked_fill_(~valid[..., None], 0)
        scores = torch.bmm(q[chunk], kv.transpose(1, 2)).float()
        scores += torch.bmm(q_rope[chunk], rope.transpose(1, 2)).float()
        scores.mul_(scaling).masked_fill_(
            ~valid[:, None], torch.finfo(scores.dtype).min
        )
        output[chunk] = torch.bmm(scores.softmax(-1).to(kv.dtype), kv)
    return output
