# Synthetic Training Prompts (`Apache-2.0`)

## `v5_ko_en_codeswitch_hotword_scripts_7937.jsonl`

- **Rows**: `7,937` bilingual Korean–English code-switching & hotword training scripts (`6,304` clean/verbatim divergent pairs).
- **License**: `Apache-2.0`.
- **Decontamination**: Filtered through `ZeroLeakageBlocker` against `TeamUNIVA`, `HiKE`, `FLEURS`, `Gate 5B`, `Gate 6A`, `Gate 6B`, `AirPods-53`, and laptop mic test splits (`0` overlap).
- **Schema**:
  - `id`: deterministic content-hashed sample ID
  - `source`, `domain`, `license`, `lang`
  - `text_clean`: target `<|clean|>` transcript with fillers/stutters removed and proper English technical orthography preserved
  - `text_verbatim`: spoken `<|verbatim|>` transcript including natural Korean/English hesitations and repetitions
  - `is_clean_divergent`: boolean indicating whether `text_clean != text_verbatim`
  - `hotwords_pos`: positive domain/entity terms present in the utterance (for `<|startofcontext|>` prompting)
  - `hotwords_neg`: hard-negative distractor terms absent from the utterance (for false-trigger suppression)

### Domain Coverage (20 Domains)

`speech_audio_ml` (559), `backend_infra` (547), `frontend_mobile` (482), `git_workflow` (478), `security_network` (476), `gaming_3d_media` (464), `hardware_devices` (463), `systems_rust_cpp` (449), `korean_companies_brands` (441), `korean_names_tech_mix` (440), `finance_crypto` (435), `numbers_units_symbols` (422), `everyday_ko_en` (421), `startup_product` (390), `business_marketing` (368), `academic_science` (277), `data_analytics` (250), `spontaneous_meeting_dictation` (217), `ai_llm_research` (183), `medical_bio` (175).

### Synthesizing Audio (`100% Apache-2.0`)

To synthesize the `7,937`-clip (`13.32 h`) multi-speaker audio corpus from these scripts using self-hosted `Qwen/Qwen3-TTS-12Hz-1.7B-{Base,CustomVoice,VoiceDesign}` (`Apache-2.0`), see [`../scripts/v5/15_synth_v513_apache_cs_tts_gpu.py`](../scripts/v5/15_synth_v513_apache_cs_tts_gpu.py).
