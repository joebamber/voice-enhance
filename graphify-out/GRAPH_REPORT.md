# Graph Report - voice-enhance  (2026-12-14)

## Corpus Check
- 41 files · ~37,008 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 604 nodes · 1203 edges · 49 communities (41 shown, 8 thin omitted)
- Extraction: 98% EXTRACTED · 2% INFERRED · 0% AMBIGUOUS · INFERRED: 30 edges (avg confidence: 0.92)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `1f29c3f2`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- bs_roformer.py
- backends.py
- updateLock
- sidon.py
- guard.py
- voice_enhance/stupase.py
- configure
- gui.py
- Session
- .__init__
- cli.py
- cfm.py
- progress.py
- WavLM_feat
- flow/modules.py
- render
- ConvFeatureExtractionModel
- ISTFT
- MultiheadAttention
- WavLM.py
- TransformerSentenceEncoderLayer
- audio.py
- voice-enhance
- CFM
- SamePad
- finish.py
- vocoder.py
- VocosBackbone
- Exception
- aidereverb.py
- silence.py
- dialogs.js
- WavLM
- try-rebuild.sh
- make_pad_mask
- .__init__
- voice-enhance
- declip
- .forward
- Progress
- CLAUDE.md
- Pinned torch/torchaudio/torchvision dependency overrides

## God Nodes (most connected - your core abstractions)
1. `main()` - 22 edges
2. `process()` - 19 edges
3. `render()` - 16 edges
4. `rebuild()` - 15 edges
5. `Session` - 14 edges
6. `MultiheadAttention` - 14 edges
7. `DiT` - 12 edges
8. `save_wav()` - 11 edges
9. `measure()` - 11 edges
10. `load()` - 10 edges

## Surprising Connections (you probably didn't know these)
- `process()` --uses--> `GuardSettings`  [INFERRED]
  src/voice_enhance/cli.py → src/voice_enhance/guard.py
- `stages_for()` --uses--> `GuardSettings`  [INFERRED]
  src/voice_enhance/cli.py → src/voice_enhance/guard.py
- `Session` --uses--> `GuardSettings`  [INFERRED]
  src/voice_enhance/gui.py → src/voice_enhance/guard.py
- `CFM` --uses--> `DiT`  [INFERRED]
  src/voice_enhance/stupase_model/flow/cfm.py → src/voice_enhance/stupase_model/flow/dit.py
- `WavLM_feat` --uses--> `WavLM`  [INFERRED]
  src/voice_enhance/stupase_model/wavlm/feature_extractor.py → src/voice_enhance/stupase_model/wavlm/WavLM.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **GUI process -> poll -> load render flow** — src_voice_enhance_gui_processfile, src_voice_enhance_gui_poll, src_voice_enhance_gui_loadenhanced, src_voice_enhance_gui_updatelock, src_voice_enhance_gui_http_api [INFERRED 0.85]

## Communities (49 total, 8 thin omitted)

### Community 0 - "bs_roformer.py"
Cohesion: 0.07
Nodes (31): beartype, beartype_typing, collections, einops, einops_layers_torch, Module, packaging, pope_pytorch (+23 more)

### Community 1 - "backends.py"
Cohesion: 0.07
Nodes (43): numpy, bandwidth_edge(), _cap_generated(), chunked(), _cv(), _cv_run(), deepfilter(), _df() (+35 more)

### Community 2 - "updateLock"
Cohesion: 0.12
Nodes (24): bindControls(), change(), computePeaks() (dB peaks), dirty(), draw(), fetchBuffer(), frame(), GUI HTTP API (/api/info, /api/apply, /api/status, /api/upload, /api/save, /api/choose, /api/cancel, /api/reveal, /api/start, /audio/*) (+16 more)

### Community 3 - "sidon.py"
Cohesion: 0.23
Nodes (15): _features_on(), follow_pitch(), _lag(), _lift_gain(), _load(), ndarray, Sidon: speech restoration that re-synthesises the voice as close-mic studio…, Per-sample gain that raises speech quieter than LIFT_BELOW_DB under the loudest… (+7 more)

### Community 4 - "guard.py"
Cohesion: 0.20
Nodes (16): dataclasses, apply_guard(), _frame_db(), guard_mask(), GuardSettings, _local_floor(), ndarray, Laughter guard. Speech enhancers (Adobe's included) are trained to keep… (+8 more)

### Community 5 - "voice_enhance/stupase.py"
Cohesion: 0.24
Nodes (13): io, fraction(), _cross(), _cuts(), _load(), StuPASE, ndarray, StuPASE: generative speech enhancement built to keep the speaker's own voice.… (+5 more)

### Community 6 - "configure"
Cohesion: 0.33
Nodes (6): available(), configure(), Check the settings and apply the ones the engines read globally., available(), available_follow(), available()

### Community 7 - "gui.py"
Cohesion: 0.13
Nodes (15): http_server, json, os, shlex, shutil, handler(), voice-enhance --gui: the same pipeline behind a page in your browser. A small…, serve() (+7 more)

### Community 8 - "Session"
Cohesion: 0.08
Nodes (19): Dialogs, job_key(), LinuxDialogs, Path, What a render depends on: the output format only matters when saving. No…, Loads the file so the original can be played; it's processed when the page asks., Queues a render if the settings change the sound; returns its job number.…, Stops the render in progress (at its next progress tick) and drops any queued… (+11 more)

### Community 9 - ".__init__"
Cohesion: 0.23
Nodes (6): AdaLayerNorm, AttnBlock, nonlinearity(), Normalize(), Adaptive Layer Normalization module with learnable embeddings per…, ResnetBlock

### Community 10 - "cli.py"
Cohesion: 0.13
Nodes (25): argparse, ArgumentParser, available_backends(), clearvoice_available(), cleanup_key(), finishing(), gather(), log() (+17 more)

### Community 11 - "cfm.py"
Cohesion: 0.22
Nodes (11): importlib_resources, omegaconf, random, default(), list_str_to_idx(), list_str_to_tensor(), mask_from_frac_lengths(), mask_from_start_end_indices() (+3 more)

### Community 12 - "progress.py"
Cohesion: 0.19
Nodes (12): contextlib, attempt(), device(), _empty_cache(), Run the slow models on the GPU when there is one: an NVIDIA card (CUDA) on…, fn(device), on the GPU if possible, else on the CPU., where(), One progress bar per output file, split into weighted stages. Weights are rough… (+4 more)

### Community 13 - "WavLM_feat"
Cohesion: 0.36
Nodes (3): wav: (B, L) or (B, 1, L), WavLM_feat, WavLMConfig

### Community 14 - "flow/modules.py"
Cohesion: 0.06
Nodes (26): FloatTensor, librosa_filters, DiT, InputEmbedding, text: phonetic representations, (B, Nt, D), TextEmbedding, AdaLayerNorm, AdaLayerNorm_Final (+18 more)

### Community 15 - "render"
Cohesion: 0.21
Nodes (18): CompletedProcess, _input(), level_stage(), loudness_stage(), measure(), polish_stage(), Path, Name the format for our own WAVs: near-constant float data (Sidon's output in… (+10 more)

### Community 17 - "ISTFT"
Cohesion: 0.25
Nodes (5): ISTFT, Tensor, Custom implementation of ISTFT since torch.istft doesn't allow custom padding…, Compute the Inverse Short Time Fourier Transform (ISTFT) of a complex…, Forward pass of the ISTFTHead module. Args: x (Tensor): Input tensor of shape…

### Community 18 - "MultiheadAttention"
Cohesion: 0.35
Nodes (4): MultiheadAttention, Tensor, Multi-headed attention. See "Attention Is All You Need" for more details., Input shape: Time x Batch x Channel Args: key_padding_mask (ByteTensor,…

### Community 19 - "WavLM.py"
Cohesion: 0.22
Nodes (10): logging, math, gelu(), gelu_accurate(), get_activation_fn(), GradMultiply, Returns the activation function corresponding to `activation`, torch_nn (+2 more)

### Community 20 - "TransformerSentenceEncoderLayer"
Cohesion: 0.18
Nodes (6): GLU_Linear, Construct an MultiHeadedAttention object., Swish, Implements a Transformer Encoder Layer used in BERT/XLM style pre-trained…, LayerNorm is applied either before or after the self-attention/ffn modules…, TransformerSentenceEncoderLayer

### Community 21 - "audio.py"
Cohesion: 0.15
Nodes (16): pathlib, re, soundfile, _bounds(), _channels(), load(), polish_filters(), ndarray (+8 more)

### Community 22 - "voice-enhance"
Cohesion: 0.22
Nodes (8): Commands, In the root folder, Install, On a Mac (Homebrew), On Linux, The app, Tuning the background noise, voice-enhance

### Community 23 - "CFM"
Cohesion: 0.21
Nodes (5): CFM, no_grad, MelSpec, exists(), lens_to_mask()

### Community 24 - "SamePad"
Cohesion: 0.28
Nodes (4): init_bert_params(), Initialize the weights specific to the BERT Model. This overrides the default…, SamePad, TransformerEncoder

### Community 25 - "finish.py"
Cohesion: 0.31
Nodes (8): _eq(), _level_gain(), ndarray, Finishing touches on the finished voice, after Studio mic: even out the level,…, `level_db`: raise quieter speech by up to this much (and lower louder speech by…, Per-frame linear gain riding speech towards its median level. Outside speech…, One second-order-sections filter for the tone settings that are on, or None., run()

### Community 26 - "vocoder.py"
Cohesion: 0.36
Nodes (5): ptflops, ISTFTHead, ISTFT Head module for predicting STFT complex coefficients. Args: dim (int):…, VocosVocoder, torch

### Community 27 - "VocosBackbone"
Cohesion: 0.22
Nodes (5): ConvNeXtBlock, Tensor, Vocos backbone module built with ConvNeXt blocks. Supports additional…, ConvNeXt Block adapted from https://github.com/facebookresearch/ConvNeXt to 1D…, VocosBackbone

### Community 28 - "Exception"
Cohesion: 0.40
Nodes (5): Exception, Cancelled, NewFile, A different file was opened while this one was processing., The page's Cancel button was pressed.

### Community 29 - "aidereverb.py"
Cohesion: 0.29
Nodes (7): functools, _load(), ndarray, AI dereverb: anvuew's dereverb_room, a BS-Roformer that removes room reverb…, 48 kHz mono in, the same with the room reverb removed (fully: blend for less)., run(), warnings

### Community 30 - "silence.py"
Cohesion: 0.39
Nodes (7): ndarray, Skip long silences in the slow models (AI dereverb, Sidon). They do as much…, Sample ranges to skip: silences of at least MIN_GAP_S, less PAD_S at each end., fn(audio) -> same-length audio, run only on the parts that aren't long silence., regions(), skip(), skipped_fraction()

### Community 32 - "WavLM"
Cohesion: 0.39
Nodes (5): compute_mask_indices(), ndarray, Tensor, Computes random mask spans for a given shape Args: shape: the the shape for…, WavLM

### Community 34 - "make_pad_mask"
Cohesion: 0.67
Nodes (3): make_pad_mask(), Tensor, Make mask tensor containing indices of padded part. See description of…

### Community 35 - ".__init__"
Cohesion: 0.20
Nodes (4): Fp32GroupNorm, Fp32LayerNorm, quant_noise(), Wraps modules and applies quantization noise to the weights for subsequent…

### Community 37 - "declip"
Cohesion: 0.47
Nodes (5): declip(), find_clipping(), ndarray, Repair hard clipping before cleanup. Where the recorder ran out of headroom the…, Returns the repaired audio and how many clipped runs were fixed.

## Knowledge Gaps
- **12 isolated node(s):** `voice-enhance`, `try-rebuild.sh script`, `PATH`, `graphify`, `On a Mac (Homebrew)` (+7 more)
  These have ≤1 connection - possible missing edges or undocumented components.
- **8 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `MultiheadAttention` connect `MultiheadAttention` to `ConvFeatureExtractionModel`, `.__init__`, `WavLM.py`, `TransformerSentenceEncoderLayer`?**
  _High betweenness centrality (0.034) - this node is a cross-community bridge._
- **Why does `Session` connect `Session` to `guard.py`, `gui.py`?**
  _High betweenness centrality (0.023) - this node is a cross-community bridge._
- **Why does `BSRoformer` connect `bs_roformer.py` to `aidereverb.py`?**
  _High betweenness centrality (0.022) - this node is a cross-community bridge._
- **What connects `voice-enhance`, `try-rebuild.sh script`, `PATH` to the rest of the system?**
  _12 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `bs_roformer.py` be split into smaller, more focused modules?**
  _Cohesion score 0.07329462989840348 - nodes in this community are weakly interconnected._
- **Should `backends.py` be split into smaller, more focused modules?**
  _Cohesion score 0.07312925170068027 - nodes in this community are weakly interconnected._
- **Should `updateLock` be split into smaller, more focused modules?**
  _Cohesion score 0.1225071225071225 - nodes in this community are weakly interconnected._