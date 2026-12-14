//! Timing-only client for the unmodified Kinetic backend crates.

use std::collections::BTreeMap;
use std::error::Error;
use std::fs;
use std::path::Path;
use std::time::{Duration, Instant};

use kinetic_gguf::GgufFile;
use kinetic_server::{Backend, CpuBackend, Engine, Job, Request, Sampling};
use serde_json::{json, Value};

fn milliseconds(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1000.0
}

fn read_value(source: &str, key: &str) -> Option<u64> {
    source.lines().find_map(|line| {
        let (name, value) = line.split_once(':')?;
        if name != key {
            return None;
        }
        value.split_ascii_whitespace().next()?.parse().ok()
    })
}

fn snapshot(pss: bool) -> Value {
    let io = fs::read_to_string("/proc/self/io").unwrap_or_default();
    let status = fs::read_to_string("/proc/self/status").unwrap_or_default();
    let stat = fs::read_to_string("/proc/self/stat").unwrap_or_default();
    let mut fields = stat.rsplit_once(')').map_or("", |(_, rest)| rest).split_ascii_whitespace();
    let minor = fields.nth(7).and_then(|s| s.parse::<u64>().ok());
    let major = fields.nth(1).and_then(|s| s.parse::<u64>().ok());
    let user_ticks = fields.nth(1).and_then(|s| s.parse::<u64>().ok());
    let system_ticks = fields.next().and_then(|s| s.parse::<u64>().ok());
    let smaps = pss.then(|| fs::read_to_string("/proc/self/smaps_rollup").unwrap_or_default());
    json!({
        "minor_faults": minor, "major_faults": major,
        "user_ticks": user_ticks, "system_ticks": system_ticks,
        "storage_read_bytes": read_value(&io, "read_bytes"),
        "peak_rss_kib": read_value(&status, "VmHWM"),
        "rss_kib": read_value(&status, "VmRSS"),
        "pss_kib": smaps.as_deref().and_then(|s| read_value(s, "Pss")),
        "pss_file_kib": smaps.as_deref().and_then(|s| read_value(s, "Pss_File")),
        "pss_anon_kib": smaps.as_deref().and_then(|s| read_value(s, "Pss_Anon")),
    })
}

fn synthetic(backend: &mut dyn Backend, prompt: &[u32], max_tokens: usize) -> Value {
    let job = Job {
        sampling: &Sampling { temperature: 0.0, top_k: 1, seed: Some(42), ..Sampling::default() },
        max_tokens,
        stop_tokens: &[],
        grammar: None,
        images: &[],
        logprobs: None,
    };
    let mut ids = Vec::with_capacity(max_tokens);
    let mut stamps = Vec::with_capacity(max_tokens);
    let mut after_first = None;
    let mut boundary_probe_ms = None;
    let before = snapshot(false);
    let start = Instant::now();
    let timings = backend.generate(prompt, &job, &mut |tokens| {
        assert_eq!(tokens.len(), 1, "plain generation must deliver each token individually");
        stamps.push(milliseconds(start.elapsed()));
        ids.push(tokens[0]);
        if ids.len() == 1 && max_tokens > 1 {
            let at = Instant::now();
            after_first = Some(snapshot(false));
            boundary_probe_ms = Some(milliseconds(at.elapsed()));
        }
        true
    });
    let after = snapshot(true);
    assert_eq!(timings.cached_tokens, 0);
    assert_eq!(ids.len(), max_tokens);
    json!({
        "prompt_tokens": timings.prompt_tokens, "cached_tokens": timings.cached_tokens,
        "prefill_ms": milliseconds(timings.prefill), "decode_ms": milliseconds(timings.decode),
        "decode_advances": ids.len() - 1, "output_ids": ids, "callback_ms": stamps,
        "before": before, "after_first": after_first, "after": after,
        "boundary_probe_ms": boundary_probe_ms,
    })
}

fn main() -> Result<(), Box<dyn Error + Send + Sync>> {
    let start = Instant::now();
    let arguments: Vec<String> = std::env::args().collect();
    let [_, filename, count, device, workload] = arguments.as_slice() else {
        return Err("usage: inference-probe FILE THREADS cpu|vulkan prefill|decode|text|logits".into());
    };
    rayon::ThreadPoolBuilder::new().num_threads(count.parse()?).build_global()?;
    let file = GgufFile::open(Path::new(filename))?;
    let model = kinetic_models::load(&file)?;
    model.disable_shortlist();
    let model_parsed_ms = milliseconds(start.elapsed());
    let (mut backend, device_name): (Box<dyn Backend + '_>, String) = match device.as_str() {
        "cpu" => (Box::new(CpuBackend::plain(&model)), "CPU".into()),
        #[cfg(vulkan)]
        "vulkan" => {
            let backend = kinetic_server::VulkanBackend::plain(&model, 2048, false)?;
            let name = backend.device().to_owned();
            (Box::new(backend), name)
        }
        _ => return Err("requested backend absent".into()),
    };
    let backend_ready_ms = milliseconds(start.elapsed());
    let vocab = model.n_vocab() as u64;
    let ids: Vec<u32> = (0..512).map(|i| (i * 2_654_435_761 % vocab) as u32).collect();
    let setup = snapshot(false);
    let result = match workload.as_str() {
        "prefill" => synthetic(backend.as_mut(), &ids, 1),
        "decode" => synthetic(backend.as_mut(), &ids[..1], 129),
        "logits" => {
            let prompt = match std::env::var("CANOPY_BENCH_LOGIT_IDS") {
                Ok(tokens) => tokens.split(',').map(str::parse).collect::<Result<Vec<u32>, _>>()?,
                Err(_) => ids[..32].to_vec(),
            };
            if prompt.is_empty() || prompt.iter().any(|&id| u64::from(id) >= vocab) {
                return Err("invalid logit prompt".into());
            }
            let logits = backend.logits(&prompt, false)?;
            assert_eq!(logits.len(), vocab as usize);
            assert!(logits.iter().all(|logit| logit.is_finite()));
            json!({"prompt_tokens": prompt.len(), "prompt_ids": prompt, "logits": logits})
        }
        "text" => {
            let engine = Engine::new("dense-baseline", file.header(), backend, 2048)?.without_zero_wait();
            let engine_ready_ms = milliseconds(start.elapsed());
            let request = Request {
                sampling: Sampling { temperature: 0.0, top_k: 1, seed: Some(42), ..Sampling::default() },
                max_tokens: Some(64),
                stop: Vec::new(),
                grammar: None,
            };
            let request_start = Instant::now();
            let messages = [json!({"role": "user", "content": "Explain in three short sentences why leaves change color in autumn."})];
            let prompt = engine.chat_prompt(&messages, &Default::default())?;
            let mut visible_ms = Vec::new();
            let completion = engine.complete(&prompt, &request, &mut |part, tokens| {
                if !part.content.is_empty() {
                    visible_ms.push((tokens, milliseconds(request_start.elapsed())));
                }
                true
            })?;
            json!({
                "engine_ready_ms": engine_ready_ms, "visible_callback_ms": visible_ms,
                "prompt_ids": completion.prompt_ids, "output_ids": completion.output_ids,
                "text": completion.content, "prefill_ms": milliseconds(completion.timings.prefill),
                "decode_ms": milliseconds(completion.timings.decode), "after": snapshot(true),
            })
        }
        _ => return Err("unknown workload".into()),
    };
    let mut types = BTreeMap::new();
    for tensor in &file.header().tensors {
        *types.entry(tensor.ty.to_string()).or_insert(0) += 1;
    }
    println!("{}", json!({
        "backend": device_name, "threads": rayon::current_num_threads(),
        "workload": workload, "model_parsed_ms": model_parsed_ms, "backend_ready_ms": backend_ready_ms,
        "model_bytes": file.len(), "tensor_types": types, "setup": setup, "result": result,
    }));
    Ok(())
}
