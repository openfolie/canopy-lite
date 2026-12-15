#![allow(dead_code)]
mod kdot;
mod q8;
mod q8k;
use kinetic_gguf::GgufFile;
use kinetic_quant::TensorType;
use std::hint::black_box;
use std::time::Instant;
use std::path::Path;
use q8::Q8;

fn main() {
    assert!(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("avxvnni"));
    assert!(is_x86_feature_detected!("f16c") && is_x86_feature_detected!("fma"));
    let path = std::env::args().nth(1).unwrap();
    let file = GgufFile::open(Path::new(&path)).unwrap();
    let info = file.header().tensor("blk.0.ffn_gate.weight").unwrap();
    assert_eq!(info.ty, TensorType::Q5_0);
    assert_eq!(info.dims, [896, 4864]);
    let row = &file.tensor_data(info)[..28 * 22];
    let x: Vec<_> = (0..896).map(|i| ((i * 37 % 127) as f32 - 63.0) / 63.0).collect();
    let x = Q8::quantize(&x);
    let avx2 = black_box(kdot::kernel32_n::<1>(info.ty).unwrap());
    let vnni = black_box(kdot::kernel32(info.ty).unwrap());
    let reference = avx2(row, [&x])[0];
    assert_eq!(vnni(row, &x).to_bits(), reference.to_bits());
    let repetitions = 300_000;
    for pair in 0..=12 {
        for alternate in 0..2 {
            let is_vnni = (pair + alternate) % 2 == 0;
            let start = Instant::now();
            if is_vnni {
                for _ in 0..repetitions {
                    black_box(vnni(black_box(row), black_box(&x)));
                }
            } else {
                for _ in 0..repetitions {
                    black_box(avx2(black_box(row), [black_box(&x)])[0]);
                }
            }
            let elapsed = start.elapsed().as_nanos();
            let kernel = if is_vnni { "vnni" } else { "avx2" };
            println!("{pair},{kernel},{repetitions},{elapsed},{}", reference.to_bits());
        }
    }
}
