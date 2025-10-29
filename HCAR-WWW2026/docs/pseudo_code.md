### Algorithm 1: HCAR Continual Training (ms-swift)

```
for each domain task T_i:
    # Phase 1: Anchor Construction
    1. Use M_{i-1} to sample K responses at high temperature (τ = 1.5)
    2. Evaluate stability with LLM-as-a-Judge
    3. Compute token-weighted confidence score c_old(x)

    # Phase 2: Anchor-Regularized Fine-Tuning
    4. Fine-tune with ms-swift:
         L = L_SFT + λ * max(0, c_old(x) - c_new(x) - δ)
    5. Save M_i and anchors
```
