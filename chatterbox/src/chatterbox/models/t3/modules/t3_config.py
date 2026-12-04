from ..llama_configs import LLAMA_CONFIGS


class T3Config:
    """Hyperparameters for T3. Class attributes are the original Chatterbox defaults;
    `turbo()` returns an instance set up for Chatterbox-Turbo."""
    start_text_token = 255
    stop_text_token = 0
    text_tokens_dict_size = 704
    max_text_tokens = 2048

    start_speech_token = 6561
    stop_speech_token = 6562
    speech_tokens_dict_size = 8194
    max_speech_tokens = 4096

    llama_config_name = "Llama_520M"
    input_pos_emb = "learned"
    speech_cond_prompt_len = 150

    # For T3CondEnc
    encoder_type = "voice_encoder"
    speaker_embed_size = 256
    use_perceiver_resampler = True
    emotion_adv = True

    @property
    def n_channels(self):
        return LLAMA_CONFIGS[self.llama_config_name]["hidden_size"]

    @classmethod
    def turbo(cls):
        """Chatterbox-Turbo: GPT-2 medium backbone, GPT-2 text tokenizer, no emotion/CFG
        conditioning and no perceiver; a longer speech prompt instead."""
        hp = cls()
        hp.text_tokens_dict_size = 50276
        hp.llama_config_name = "GPT2_medium"
        hp.speech_tokens_dict_size = 6563
        hp.input_pos_emb = None
        hp.speech_cond_prompt_len = 375
        hp.use_perceiver_resampler = False
        hp.emotion_adv = False
        return hp
