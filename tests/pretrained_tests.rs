//! Checkpoint generation against a tiny local Llama checkpoint built at test time.
use std::{fs, path::Path};

use anyhow::Result;
use candle_core::{DType, Device};
use candle_nn::{VarBuilder, VarMap};
use candle_transformers::models::llama::{Llama, LlamaConfig};
use katala_slm::inference::{engine::GenerateOptions, pretrained::PretrainedLlama};
use serde_json::{json, Value};

const WORDS: usize = 30;
const CONTEXT: usize = 16;

fn vocab() -> Value {
    let mut vocab = serde_json::Map::new();
    vocab.insert("<unk>".into(), json!(0));
    vocab.insert("<pad>".into(), json!(1));
    for i in 2..WORDS {
        vocab.insert(format!("w{i}"), json!(i));
    }
    Value::Object(vocab)
}

fn config(eos: Value) -> Value {
    json!({
        "model_type": "llama",
        "hidden_act": "silu",
        "hidden_size": 16,
        "intermediate_size": 32,
        "vocab_size": WORDS,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": CONTEXT,
        "tie_word_embeddings": false,
        "bos_token_id": null,
        "eos_token_id": eos,
    })
}

fn tokenizer(truncation: Value, padding: Value) -> Value {
    json!({
        "version": "1.0",
        "truncation": truncation,
        "padding": padding,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": {"type": "WhitespaceSplit"},
        "post_processor": null,
        "decoder": null,
        "model": {"type": "WordLevel", "vocab": vocab(), "unk_token": "<unk>"},
    })
}

/// Writes one checkpoint directory. All directories made by one test share the weights.
fn write_checkpoint(dir: &Path, weights: &Path, eos: Value, tokenizer_json: Value) -> Result<()> {
    fs::create_dir_all(dir)?;
    fs::write(dir.join("config.json"), serde_json::to_vec(&config(eos))?)?;
    fs::write(
        dir.join("tokenizer.json"),
        serde_json::to_vec(&tokenizer_json)?,
    )?;
    fs::copy(weights, dir.join("model.safetensors"))?;
    Ok(())
}

fn random_weights(path: &Path) -> Result<()> {
    let spec: LlamaConfig = serde_json::from_value(config(Value::Null))?;
    let varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);
    Llama::load(vb, &spec.into_config(false))?;
    varmap.save(path)?;
    Ok(())
}

/// Maps a decoded word back to its id. Random weights may pick `<unk>` or `<pad>` too.
fn token_id(word: &str) -> Option<u32> {
    vocab()
        .get(word)
        .and_then(Value::as_u64)
        .map(|id| id as u32)
}

fn options(max_new_tokens: usize) -> GenerateOptions {
    GenerateOptions {
        max_new_tokens,
        ..GenerateOptions::default()
    }
}

fn prompt(words: usize) -> String {
    (0..words)
        .map(|i| format!("w{}", 2 + i % (WORDS - 2)))
        .collect::<Vec<_>>()
        .join(" ")
}

struct Fixture {
    _root: tempfile::TempDir,
    plain: PretrainedLlama,
    root: std::path::PathBuf,
    weights: std::path::PathBuf,
}

impl Fixture {
    fn new() -> Result<Self> {
        let root = tempfile::tempdir()?;
        let weights = root.path().join("weights.safetensors");
        random_weights(&weights)?;
        let plain_dir = root.path().join("plain");
        write_checkpoint(
            &plain_dir,
            &weights,
            Value::Null,
            tokenizer(Value::Null, Value::Null),
        )?;
        Ok(Self {
            plain: PretrainedLlama::load(&plain_dir, true)?,
            root: root.path().to_path_buf(),
            weights,
            _root: root,
        })
    }

    fn variant(&self, name: &str, eos: Value, tokenizer_json: Value) -> Result<PretrainedLlama> {
        let dir = self.root.join(name);
        write_checkpoint(&dir, &self.weights, eos, tokenizer_json)?;
        PretrainedLlama::load(&dir, true)
    }
}

#[test]
fn returns_only_the_generated_continuation() -> Result<()> {
    let fx = Fixture::new()?;
    let answer = fx.plain.generate_verified("w2 w3 w4", options(5))?.answer;
    let words: Vec<&str> = answer.split_whitespace().collect();
    // The prompt has three words, so an echoed prompt would make eight.
    assert_eq!(words.len(), 5, "answer was {answer:?}");
    assert!(
        words.iter().all(|w| token_id(w).is_some()),
        "answer was {answer:?}"
    );
    Ok(())
}

#[test]
fn stops_at_the_checkpoint_eos_token() -> Result<()> {
    let fx = Fixture::new()?;
    let first = fx.plain.generate_verified("w2 w3", options(1))?.answer;
    let eos = token_id(first.trim()).expect("first generated word is in the vocabulary");
    let with_eos = fx.variant("eos", json!(eos), tokenizer(Value::Null, Value::Null))?;
    assert_eq!(with_eos.generate_verified("w2 w3", options(5))?.answer, "");
    Ok(())
}

#[test]
fn rejects_requests_beyond_the_context_window() -> Result<()> {
    let fx = Fixture::new()?;
    let long = prompt(10);
    assert!(fx.plain.generate_verified(&long, options(6)).is_ok());
    let Err(err) = fx.plain.generate_verified(&long, options(7)) else {
        panic!("request past the context window must fail");
    };
    assert!(err.to_string().contains("context window"));
    Ok(())
}

#[test]
fn repeated_requests_use_independent_caches() -> Result<()> {
    let fx = Fixture::new()?;
    let first = fx.plain.generate_verified("w5 w6 w7", options(4))?.answer;
    fx.plain.generate_verified(&prompt(12), options(4))?;
    let again = fx.plain.generate_verified("w5 w6 w7", options(4))?.answer;
    assert_eq!(first, again);
    Ok(())
}

#[test]
fn saved_truncation_cannot_hide_an_oversized_prompt() -> Result<()> {
    let fx = Fixture::new()?;
    let truncating = fx.variant(
        "truncating",
        Value::Null,
        tokenizer(
            json!({"direction": "Right", "max_length": 2, "strategy": "LongestFirst", "stride": 0}),
            Value::Null,
        ),
    )?;
    assert!(truncating
        .generate_verified(&prompt(14), options(4))
        .is_err());
    Ok(())
}

#[test]
fn saved_padding_does_not_reach_the_model() -> Result<()> {
    let fx = Fixture::new()?;
    let padding = json!({
        "strategy": {"Fixed": CONTEXT},
        "direction": "Right",
        "pad_to_multiple_of": null,
        "pad_id": 1,
        "pad_type_id": 0,
        "pad_token": "<pad>",
    });
    let padded = fx.variant("padded", Value::Null, tokenizer(Value::Null, padding))?;
    let expected = fx.plain.generate_verified("w2 w3", options(4))?.answer;
    assert_eq!(
        padded.generate_verified("w2 w3", options(4))?.answer,
        expected
    );
    Ok(())
}
