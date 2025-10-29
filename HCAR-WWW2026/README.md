# HCAR: High-Confidence Anchored Regularization for Continual LLM Adaptation (WWW 2026)

This repository contains the ms-swift-based implementation of **HCAR (High-Confidence Anchored Regularization)** from our WWW 2026 paper.

HCAR provides a confidence-guided regularization framework to preserve reliable knowledge during continual domain-specific QA adaptation.

## 🔧 Training Framework
- Based on [ms-swift](https://github.com/modelscope/swift) fine-tuning toolkit
- Supports Qwen2.5, Gemma3, and other transformer-based LLMs
- Implements high-temperature sampling + token-wise confidence anchoring

## 🚀 Quick Start
```bash
bash scripts/run_continual.sh
```

## 📘 Reference
> Anonymous (2026). *HCAR: High-Confidence Anchored Regularization for Effective Continual LLM Adaptation*. In WWW 2026.
