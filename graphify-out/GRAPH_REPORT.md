# Graph Report - voice-enhance  (2026-12-14)

## Corpus Check
- Corpus is ~36,457 words - fits in a single context window. You may not need a graph.

## Summary
- 641 nodes · 1317 edges · 47 communities (24 shown, 23 thin omitted)
- Extraction: 96% EXTRACTED · 4% INFERRED · 0% AMBIGUOUS · INFERRED: 58 edges (avg confidence: 0.89)
- Token cost: 80,726 input · 0 output

## Community Hubs (Navigation)
- RoFormer Dereverb Model
- DSP Backends & Rebuild
- Browser GUI & Feature Docs
- Sidon Re-synthesis & Finish
- Guard, Protect & Silence
- StuPASE Runner & Progress
- GUI HTTP Handler & Dialogs
- Audio IO & ffmpeg
- GUI Session & Settings
- Vocos Vocoder Backbone
- CLI Pipeline Stages
- Flow Matching Utils
- CLI Main & Rendering
- WavLM Feature Model
- DiT Attention Processors
- Loudness & Polish Stages
- WavLM Conv Feature Extractor
- ISTFT Vocoder Head
- WavLM Multihead Attention
- WavLM Helpers & Activations
- WavLM Encoder Layer
- DiT Embeddings
- DiT Transformer
- CFM Sampler
- WavLM Transformer Encoder
- Mel Spectrogram
- DiT FeedForward & Norm
- Cancellation Exceptions
- Input & Conv Position Embedding
- Timestep Embedding
- macOS Dialogs (JS)
- GRN Layer
- Rebuild Try Script
- Pad Mask Helper
- Quantization Noise
- Project Root
- Declip Concept
- Level Speech Concept

## God Nodes (most connected - your core abstractions)
1. `main()` - 25 edges
2. `process()` - 21 edges
3. `render()` - 18 edges
4. `rebuild()` - 15 edges
5. `Session` - 15 edges
6. `MultiheadAttention` - 14 edges
7. `handler()` - 13 edges
8. `load()` - 12 edges
9. `save_wav()` - 12 edges
10. `stitch()` - 12 edges

## Surprising Connections (you probably didn't know these)
- `SPECS (setting on/off specs)` --conceptually_related_to--> `LUFS loudness normalisation + true-peak limiter`  [INFERRED]
  src/voice_enhance/gui.html → README.md
- `GUI HTTP API (/api/info, /api/apply, /api/status, /api/upload, /api/save, /api/choose, /api/cancel, /api/reveal, /api/start, /audio/*)` --implements--> `voice-enhance --gui browser app`  [INFERRED]
  src/voice_enhance/gui.html → README.md
- `syncControls()` --references--> `AI dereverb (anvuew dereverb_room BS-Roformer)`  [EXTRACTED]
  src/voice_enhance/gui.html → README.md
- `syncControls()` --references--> `Lift quiet speech (before Sidon)`  [EXTRACTED]
  src/voice_enhance/gui.html → README.md
- `syncControls()` --references--> `Follow original pitch (PSOLA via Praat)`  [EXTRACTED]
  src/voice_enhance/gui.html → README.md

## Import Cycles
- 2-file cycle: `src/voice_enhance/cli.py -> src/voice_enhance/gui.py -> src/voice_enhance/cli.py`

## Hyperedges (group relationships)
- **Studio mic re-synthesis options and their helpers** — readme_sidon, readme_stupase, readme_sidon_stupase, readme_stupase_crossover, readme_lift_quiet, readme_follow_pitch [EXTRACTED 1.00]
- **Controls that tune DeepFilterNet noise removal** — readme_deepfilternet, readme_max_reduction, readme_protect, readme_laughter_guard, readme_blend, readme_background_gate, readme_dehiss [EXTRACTED 1.00]
- **GUI process -> poll -> load render flow** — src_voice_enhance_gui_processfile, src_voice_enhance_gui_poll, src_voice_enhance_gui_loadenhanced, src_voice_enhance_gui_updatelock, src_voice_enhance_gui_http_api [INFERRED 0.85]

## Communities (47 total, 23 thin omitted)

### Community 0 - "RoFormer Dereverb Model"
Cohesion: 0.05
Nodes (24): attempt(), device(), where(), _load(), run(), _run(), Attend, default() (+16 more)

### Community 1 - "DSP Backends & Rebuild"
Cohesion: 0.07
Nodes (24): bandwidth_edge(), _cap_generated(), chunked(), _cv(), _cv_run(), deepfilter(), run(), _df() (+16 more)

### Community 2 - "Browser GUI & Feature Docs"
Cohesion: 0.06
Nodes (49): Pinned torch/torchaudio/torchvision dependency overrides, A/B original vs enhanced listening, AI dereverb (anvuew dereverb_room BS-Roformer), Apple Silicon GPU device (VOICE_ENHANCE_DEVICE), Background gate, Blend original, --compare laughter-guard comparison, dB-scaled waveform display (+41 more)

### Community 3 - "Sidon Re-synthesis & Finish"
Cohesion: 0.09
Nodes (20): _bounds(), spans(), stitch(), active(), _eq(), _level_gain(), run(), fraction() (+12 more)

### Community 4 - "Guard, Protect & Silence"
Cohesion: 0.12
Nodes (11): declip(), find_clipping(), _frame_db(), guard_mask(), _local_floor(), _runs(), _levels(), protect() (+3 more)

### Community 5 - "StuPASE Runner & Progress"
Cohesion: 0.11
Nodes (8): Progress, progress(), _cross(), _cuts(), _load(), StuPASE, run(), _synthesise()

### Community 6 - "GUI HTTP Handler & Dialogs"
Cohesion: 0.14
Nodes (14): available(), configure(), Dialogs, handler(), _allowed(), _body(), do_GET(), do_POST() (+6 more)

### Community 7 - "Audio IO & ffmpeg"
Cohesion: 0.13
Nodes (4): _channels(), load(), require_ffmpeg(), _run()

### Community 8 - "GUI Session & Settings"
Cohesion: 0.15
Nodes (6): short(), job_key(), sample_of(), Session, settings_label(), to_argv()

### Community 9 - "Vocos Vocoder Backbone"
Cohesion: 0.13
Nodes (7): AdaLayerNorm, AttnBlock, ConvNeXtBlock, nonlinearity(), Normalize(), ResnetBlock, VocosBackbone

### Community 10 - "CLI Pipeline Stages"
Cohesion: 0.18
Nodes (11): clearvoice_available(), cleanup_key(), finishing(), memo(), parser(), process(), stages_for(), stupase_rebuilds() (+3 more)

### Community 11 - "Flow Matching Utils"
Cohesion: 0.26
Nodes (9): default(), exists(), lens_to_mask(), list_str_to_idx(), list_str_to_tensor(), mask_from_frac_lengths(), mask_from_start_end_indices(), maybe_masked_mean() (+1 more)

### Community 12 - "CLI Main & Rendering"
Cohesion: 0.18
Nodes (11): save_wav(), available_backends(), gather(), log(), main(), rebuild_wanted(), render(), source_lufs() (+3 more)

### Community 13 - "WavLM Feature Model"
Cohesion: 0.18
Nodes (4): WavLM_feat, compute_mask_indices(), WavLM, WavLMConfig

### Community 14 - "DiT Attention Processors"
Cohesion: 0.16
Nodes (4): Attention, AttnProcessor, JointAttnProcessor, RMSNorm

### Community 15 - "Loudness & Polish Stages"
Cohesion: 0.21
Nodes (7): _input(), level_stage(), loudness_stage(), measure(), polish_filters(), polish_stage(), _render()

### Community 16 - "WavLM Conv Feature Extractor"
Cohesion: 0.19
Nodes (5): Fp32GroupNorm, Fp32LayerNorm, TransposeLast, ConvFeatureExtractionModel, block()

### Community 17 - "ISTFT Vocoder Head"
Cohesion: 0.16
Nodes (3): ISTFT, ISTFTHead, VocosVocoder

### Community 19 - "WavLM Helpers & Activations"
Cohesion: 0.27
Nodes (4): gelu(), gelu_accurate(), get_activation_fn(), GradMultiply

### Community 20 - "WavLM Encoder Layer"
Cohesion: 0.18
Nodes (3): GLU_Linear, Swish, TransformerSentenceEncoderLayer

### Community 21 - "DiT Embeddings"
Cohesion: 0.25
Nodes (4): TextEmbedding, ConvNeXtV2Block, get_pos_embed_indices(), precompute_freqs_cis()

### Community 22 - "DiT Transformer"
Cohesion: 0.25
Nodes (3): DiT, AdaLayerNorm_Final, DiTBlock

### Community 24 - "WavLM Transformer Encoder"
Cohesion: 0.24
Nodes (3): init_bert_params(), SamePad, TransformerEncoder

### Community 28 - "Cancellation Exceptions"
Cohesion: 0.40
Nodes (3): Cancelled, NewFile, on_move()

## Knowledge Gaps
- **9 isolated node(s):** `voice-enhance`, `PATH`, `De-hiss`, `Blend original`, `Declip` (+4 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 213 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **23 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `StuPASE` connect `StuPASE Runner & Progress` to `ISTFT Vocoder Head`, `StuPASE Model Imports`, `WavLM Feature Model`, `CFM Sampler`?**
  _High betweenness centrality (0.035) - this node is a cross-community bridge._
- **What connects `voice-enhance`, `PATH`, `De-hiss` to the rest of the system?**
  _9 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `RoFormer Dereverb Model` be split into smaller, more focused modules?**
  _Cohesion score 0.05179982440737489 - nodes in this community are weakly interconnected._
- **Why does `MultiheadAttention` connect `WavLM Multihead Attention` to `WavLM Helpers & Activations`, `WavLM Encoder Layer`?**
  _High betweenness centrality (0.031) - this node is a cross-community bridge._
- **Should `DSP Backends & Rebuild` be split into smaller, more focused modules?**
  _Cohesion score 0.06821480406386067 - nodes in this community are weakly interconnected._
- **Why does `Session` connect `GUI Session & Settings` to `CLI Pipeline Stages`, `CLI Main & Rendering`, `GUI HTTP Handler & Dialogs`, `Audio IO & ffmpeg`?**
  _High betweenness centrality (0.021) - this node is a cross-community bridge._
- **Should `Browser GUI & Feature Docs` be split into smaller, more focused modules?**
  _Cohesion score 0.06352941176470588 - nodes in this community are weakly interconnected._