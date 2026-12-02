use anyhow::Result;
use candle_core::{DType, Device, Tensor};
use katala_slm::{
    inference::{engine::GenerateOptions, pretrained::PretrainedLlama},
    model::{config::ModelConfig, transformer::TransformerModel},
};
use std::{collections::HashMap, fs};
use tokenizers::{
    models::wordlevel::WordLevel, pre_tokenizers::whitespace::Whitespace, PaddingParams,
    PaddingStrategy, Tokenizer, TruncationParams,
};

#[test]
fn model_generates_logits() -> Result<()> {
    let config = ModelConfig {
        vocab_size: 256,
        hidden_size: 64,
        intermediate_size: 128,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        max_position_embeddings: 64,
        rope_theta: 10_000.0,
        rms_norm_eps: 1e-6,
    };
    let model = TransformerModel::new(config.clone(), true)?;
    let input =
        Tensor::from_vec(vec![1u32, 5, 10, 20], (1, 4), &model.device)?.to_dtype(DType::U32)?;
    let logits = model.forward(&input)?;
    let (b, s, v) = logits.dims3()?;
    assert_eq!(b, 1);
    assert_eq!(s, 4);
    assert_eq!(v, config.vocab_size);
    Ok(())
}

#[test]
fn research_engine_reports_empty_encoding_before_forward() -> Result<()> {
    use katala_slm::inference::engine::InferenceEngine;
    let engine = InferenceEngine::new(
        ModelConfig {
            vocab_size: 64,
            hidden_size: 16,
            intermediate_size: 32,
            num_hidden_layers: 1,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            max_position_embeddings: 16,
            ..Default::default()
        },
        true,
    )?;
    let err = engine
        .generate("test", GenerateOptions::default())
        .unwrap_err();
    assert!(err.to_string().contains("no tokens"));
    Ok(())
}

#[test]
fn cli_requires_checkpoint_and_rejects_an_incomplete_directory() {
    use std::process::Command;
    let dir = tempfile::tempdir().unwrap();
    let infer = || {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_katala-slm"));
        cmd.args(["--cpu", "infer", "--prompt", "test"]);
        cmd
    };
    let missing = infer().output().unwrap();
    assert!(!missing.status.success());
    assert!(String::from_utf8_lossy(&missing.stderr).contains("--model"));
    let incomplete = infer().arg("--model").arg(dir.path()).output().unwrap();
    assert!(!incomplete.status.success());
    assert!(String::from_utf8_lossy(&incomplete.stderr).contains("config.json"));
}

fn tiny_pretrained_checkpoint() -> Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    let tokens = ["[UNK]", "[PAD]", "seed", "step", "stop", "other"];
    let config = serde_json::json!({
        "model_type": "llama",
        "hidden_act": "silu",
        "vocab_size": tokens.len(),
        "hidden_size": 2,
        "intermediate_size": 2,
        "num_hidden_layers": 1,
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        "max_position_embeddings": 4,
        "rms_norm_eps": 1e-5,
        "eos_token_id": 4
    });
    fs::write(dir.path().join("config.json"), serde_json::to_vec(&config)?)?;

    let vocabulary = tokens
        .iter()
        .enumerate()
        .map(|(id, token)| (token.to_string(), id as u32))
        .collect();
    let words = WordLevel::builder()
        .vocab(vocabulary)
        .unk_token("[UNK]".into())
        .build()
        .map_err(|err| anyhow::anyhow!("build fixture tokenizer: {err}"))?;
    let mut tokenizer = Tokenizer::new(words);
    tokenizer.with_pre_tokenizer(Some(Whitespace));
    tokenizer
        .with_truncation(Some(TruncationParams {
            max_length: 2,
            ..Default::default()
        }))
        .map_err(|err| anyhow::anyhow!("configure fixture truncation: {err}"))?;
    tokenizer.with_padding(Some(PaddingParams {
        strategy: PaddingStrategy::Fixed(2),
        pad_id: 1,
        pad_token: "[PAD]".into(),
        ..Default::default()
    }));
    tokenizer
        .save(dir.path().join("tokenizer.json"), false)
        .map_err(|err| anyhow::anyhow!("save fixture tokenizer: {err}"))?;

    let device = &Device::Cpu;
    // Zero projections leave the last token's embedding intact while still
    // exercising one block's attention cache. Greedy output is seed → step → stop.
    let embeddings = Tensor::new(
        &[
            [0.0f32, 1.0],
            [0.0, 1.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 0.0],
            [0.0, 1.0],
        ],
        device,
    )?;
    let output = Tensor::new(
        &[
            [0.0f32, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 0.0],
        ],
        device,
    )?;
    let norm = Tensor::ones(2, DType::F32, device)?;
    let projection = Tensor::zeros((2, 2), DType::F32, device)?;
    let mut weights = HashMap::from([
        ("model.embed_tokens.weight".to_string(), embeddings),
        ("lm_head.weight".to_string(), output),
        ("model.norm.weight".to_string(), norm.clone()),
        (
            "model.layers.0.input_layernorm.weight".to_string(),
            norm.clone(),
        ),
        (
            "model.layers.0.post_attention_layernorm.weight".to_string(),
            norm,
        ),
    ]);
    for name in [
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
    ] {
        weights.insert(format!("model.layers.0.{name}.weight"), projection.clone());
    }
    candle_core::safetensors::save(&weights, dir.path().join("model.safetensors"))?;
    Ok(dir)
}

fn greedy(max_new_tokens: usize) -> GenerateOptions {
    GenerateOptions {
        max_new_tokens,
        temperature: 0.0,
        top_p: 1.0,
    }
}

#[test]
fn pretrained_checks_the_full_prompt_and_requested_budget() -> Result<()> {
    let dir = tiny_pretrained_checkpoint()?;
    let model = PretrainedLlama::load(dir.path(), true)?;
    for (prompt, limit) in [("seed seed seed seed seed", 1), ("seed seed seed", 2)] {
        let err = model.generate_verified(prompt, greedy(limit)).unwrap_err();
        assert!(err.to_string().contains("exceeds the model context window"));
    }
    assert_eq!(
        model.generate_verified("seed seed", greedy(2))?.answer,
        "step"
    );
    Ok(())
}

#[test]
fn pretrained_returns_only_the_unpadded_continuation_and_stops_at_eos() -> Result<()> {
    let dir = tiny_pretrained_checkpoint()?;
    let model = PretrainedLlama::load(dir.path(), true)?;
    assert_eq!(model.generate_verified("seed", greedy(2))?.answer, "step");
    // The fixture's stop token is a regular tokenizer word and has a next
    // token. Continuing after EOS would add visible text.
    assert_eq!(model.generate_verified("seed", greedy(3))?.answer, "step");
    assert!(model
        .generate_verified("other", greedy(3))?
        .answer
        .is_empty());
    Ok(())
}

#[test]
fn pretrained_starts_with_a_fresh_cache_for_each_request() -> Result<()> {
    let dir = tiny_pretrained_checkpoint()?;
    let model = PretrainedLlama::load(dir.path(), true)?;
    // Multi-token prompts exercise the causal mask against each cache's length.
    for (prompt, expected) in [
        ("seed seed", "step"),
        ("other other", ""),
        ("seed seed", "step"),
    ] {
        assert_eq!(model.generate_verified(prompt, greedy(2))?.answer, expected);
    }
    Ok(())
}
