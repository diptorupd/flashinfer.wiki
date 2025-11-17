# FlashAttention Prefill: Partitioning Strategy and Cost Model

## Running Example Problem Configuration 
\`\`\`
qo_len = 128       # Query/Output sequence length
kv_len = 128       # Key/Value sequence length  
HEAD_DIM = 64      # Head dimension
num_heads = 1      # Number of attention heads
num_groups = 1     # Number of query groups (GQA)
\`\`\`

## 1. Matrix Partitioning Hierarchy

### 1.1 Grid Level (Across Threadblocks)

**Grid Dimensions:**
- `gridDim.x`: Tiles along Q sequence dimension (`qo_len / CTA_TILE_Q`)
- `gridDim.y`: Number of chunks (for splitting KV sequence across kernel launches)
- `gridDim.z`: Number of KV heads (`num_kv_heads`)

**Each threadblock is responsible for:**
- **Q tile**: `CTA_TILE_Q` rows (e.g., 16 or 32 rows of Q matrix)
- **Full KV sequence**: `kv_len` columns (or a chunk if `gridDim.y > 1`)
- **One attention head**: One head from the multi-head attention

### 1.2 Block Level (Threads Within Threadblock)

**Block Dimensions:**
- `blockDim.x` (threadIdx.x): `WARP_SIZE` (32 for CUDA, 64 for HIP)
- `blockDim.y` (threadIdx.y): `NUM_WARPS_Q` (warps along Q dimension)
- `blockDim.z` (threadIdx.z): `NUM_WARPS_KV` (warps along KV dimension)

**Total threads per block:** `WARP_SIZE × NUM_WARPS_Q × NUM_WARPS_KV`

### 1.3 KV Dimension Partitioning (Critical for Understanding Sync)

When `NUM_WARPS_KV > 1`:
- The KV sequence is **SPLIT ACROSS WARPS** within the same threadblock
- Each warp processes a different portion of the KV sequence
- `CTA_TILE_KV = NUM_MMA_KV × NUM_WARPS_KV × 16`

**Example with NUM_WARPS_KV=2, NUM_MMA_KV=4:**
\`\`\`
CTA_TILE_KV = 4 × 2 × 16 = 128 columns of K,V

Warp 0 (threadIdx.z=0): processes K[:, 0:64], V[:, 0:64]
Warp 1 (threadIdx.z=1): processes K[:, 64:128], V[:, 64:128]
\`\`\`

### 1.4 Attention Computation Strategy

**Step 1: Each warp computes PARTIAL attention results**
\`\`\`
Warp 0: O_0 = softmax(Q @ K[:, 0:64]^T) @ V[:, 0:64]
Warp 1: O_1 = softmax(Q @ K[:, 64:128]^T) @ V[:, 64:128]
\`\`\`

**Step 2: Merge using FlashAttention formula**
- Each warp maintains `(m_i, d_i, O_i)` for numerical stability
- Final result: `O = (O_0 × exp(m_0 - m_global) + O_1 × exp(m_1 - m_global)) / d_global`

**Step 3: `threadblock_sync_mdo_states` performs INTRA-THREADBLOCK merge**
- Synchronizes across `threadIdx.z` (NUM_WARPS_KV warps)
- Uses shared memory for communication
- Does NOT merge across different threadblocks

## 2. Warp Specialization Cost Model

### 2.1 Core Functions

\`\`\`cpp
get_num_warps_q(head_dim, num_warps)
get_num_warps_kv(num_warps, num_warps_q)  
get_num_mma_q(cta_tile_q, num_warps_q)
FA2DetermineCtaTileQ(head_dim, num_warps)
\`\`\`

### 2.2 Decision Tree

#### Step 1: Determine CTA_TILE_Q
`FA2DetermineCtaTileQ(head_dim, num_warps)` decides query tile size:

\`\`\`
if head_dim <= 64:
    if num_warps >= 8:
        CTA_TILE_Q = 32  # Larger tile for more warps
    else:
        CTA_TILE_Q = 16  # Smaller tile for fewer warps
else:  # head_dim > 64
    CTA_TILE_Q = 16      # Always smaller tile for larger head dims
\`\`\`

**Rationale:** 
- Larger head dimensions → more register pressure → smaller Q tiles
- More warps → can handle larger tiles efficiently

#### Step 2: Determine NUM_WARPS_Q
`get_num_warps_q(head_dim, num_warps)`:

\`\`\`
if head_dim <= 64:
    if num_warps >= 8:
        NUM_WARPS_Q = 4  # More specialization along Q
    else:
        NUM_WARPS_Q = num_warps  # All warps work on Q
else:  # head_dim > 64
    if num_warps >= 8:
        NUM_WARPS_Q = 2  # Moderate specialization
    else:
        NUM_WARPS_Q = num_warps  # All warps work on Q
\`\`\`

**Rationale:**
- With many warps (≥8), specialize: some warps focus on Q, others on KV
- With few warps, all warps collaborate on same work

#### Step 3: Determine NUM_WARPS_KV
`get_num_warps_kv(num_warps, num_warps_q)`:

\`\`\`cpp
NUM_WARPS_KV = num_warps / num_warps_q
\`\`\`

**Key Insight:** Total warps are partitioned between Q and KV dimensions:
\`\`\`
num_warps = NUM_WARPS_Q × NUM_WARPS_KV
\`\`\`

#### Step 4: Determine NUM_MMA_Q
`get_num_mma_q(cta_tile_q, num_warps_q)`:

\`\`\`cpp
NUM_MMA_Q = cta_tile_q / (16 * num_warps_q)
\`\`\`

**Meaning:** How many 16×16 MMA tiles each warp processes along Q dimension

### 2.3 Concrete Examples

#### Example 1: Small Head Dimension, Few Warps
\`\`\`
head_dim = 64
num_warps = 4

→ CTA_TILE_Q = 16 (from FA2DetermineCtaTileQ)
→ NUM_WARPS_Q = 4 (all warps on Q)
→ NUM_WARPS_KV = 4/4 = 1 (no KV splitting)
→ NUM_MMA_Q = 16/(16*4) = 0.25 → rounds to 1

Configuration: [4 warps × 1 warp, 16 Q rows]
All warps collaborate on same Q tile, no KV splitting needed.
\`\`\`

#### Example 2: Small Head Dimension, Many Warps
\`\`\`
head_dim = 64
num_warps = 8

→ CTA_TILE_Q = 32 (larger tile)
→ NUM_WARPS_Q = 4 (specialize 4 warps for Q)
→ NUM_WARPS_KV = 8/4 = 2 (2 warps split KV)
→ NUM_MMA_Q = 32/(16*4) = 0.5 → rounds to 1

Configuration: [4 warps × 2 warps, 32 Q rows]
4 warps work on Q, 2 warps split KV sequence.
threadblock_sync_mdo_states merges results from 2 KV warps.
\`\`\`

#### Example 3: Large Head Dimension, Many Warps
\`\`\`
head_dim = 128
num_warps = 8

→ CTA_TILE_Q = 16 (smaller due to register pressure)
→ NUM_WARPS_Q = 2 (light specialization)
→ NUM_WARPS_KV = 8/2 = 4 (4 warps split KV!)
→ NUM_MMA_Q = 16/(16*2) = 0.5 → rounds to 1

Configuration: [2 warps × 4 warps, 16 Q rows]
More KV splitting to handle large head dimension.
threadblock_sync_mdo_states merges results from 4 KV warps.
\`\`\`

## 3. Why This Matters for threadblock_sync_mdo_states

### 3.1 When Synchronization is Needed
\`\`\`cpp
if constexpr (KTraits::NUM_WARPS_KV > 1) {
    // Merge partial results across warps
}
\`\`\`

Only when the KV dimension is split across multiple warps do we need to:
1. Write each warp's `(O, m, d)` to shared memory
2. Synchronize with `__syncthreads()`
3. Read all warps' results
4. Compute global `m_new = max(m_0, m_1, ..., m_{NUM_WARPS_KV-1})`
5. Merge outputs with proper scaling: `O_new = Σ(O_i × exp(m_i - m_new)) / d_new`

### 3.2 Indexing Requirements
The kernel must correctly map:
- `warp_idx` (threadIdx.z) → which KV chunk this warp processed
- `lane_idx` (threadIdx.x) → which thread within warp
- `mma_q` → which query tile
- `j` (accumulator row) → which output rows this thread owns

**Critical mapping:**
\`\`\`cpp
smem_md[((warp_idx * NUM_WARPS_Q + get_warp_idx_q(tid.y)) * NUM_MMA_Q + mma_q) * 
        NARPT + j) * GROUPS_PER_WARP + lane_group_idx]
\`\`\`

This ensures each thread reads/writes the correct `(m, d)` values for the output rows it's responsible for.

## 4. Summary

The FlashAttention prefill kernel uses a sophisticated hierarchical partitioning strategy:

1. **Grid level**: Partition Q sequence and attention heads across threadblocks
2. **Block level**: Within each threadblock, partition work across warps
3. **Warp level**: Specialize warps along Q dimension (NUM_WARPS_Q) and KV dimension (NUM_WARPS_KV)
4. **Thread level**: Each thread owns specific matrix elements based on MMA layout

The cost model balances:
- **Head dimension** (register pressure)
- **Number of warps** (parallelism opportunities)
- **Tile sizes** (memory access patterns)

When `NUM_WARPS_KV > 1`, partial results must be merged using `threadblock_sync_mdo_states`, which implements the FlashAttention online softmax merging algorithm across warps within the same threadblock.