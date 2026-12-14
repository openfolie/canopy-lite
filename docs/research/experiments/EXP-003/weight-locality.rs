//! Measure the existing single-token CPU kernels on two weight access patterns.

use std::hint::black_box;
use std::path::Path;
use std::time::Instant;

use kinetic_cpu::{matmul, matmul_many};
use kinetic_gguf::GgufFile;
use kinetic_quant::{Matrix, TensorType};
use serde_json::json;

const COLS: usize = 896;
const GROUPS: usize = 24;
const PASSES: usize = 8;

enum Group<'a> {
    GateUp(Matrix<'a>, Matrix<'a>),
    Head(Matrix<'a>),
}

impl Group<'_> {
    fn call(&self, x: &[f32], left: &mut [f32], right: &mut [f32]) {
        match self {
            Group::GateUp(gate, up) => {
                matmul_many(&[gate, up], x, &mut [&mut left[..gate.rows], &mut right[..up.rows]]);
            }
            Group::Head(head) => matmul(head, x, &mut left[..head.rows]),
        }
    }

    fn bytes(&self) -> usize {
        match self {
            Group::GateUp(gate, up) => gate.data.len() + up.data.len(),
            Group::Head(head) => head.data.len(),
        }
    }
}

fn make_groups<'a>(file: &'a GgufFile, format: &str) -> Vec<Group<'a>> {
    if format == "q5_0" {
        let projection = |name: &str| {
            let info = file.header().tensor(name).expect("Qwen2 MLP tensor");
            assert_eq!(info.ty, TensorType::Q5_0);
            assert_eq!(info.dims, [COLS as u64, 4864]);
            Matrix::new(info.ty, file.tensor_data(info), 4864, COLS)
        };
        (0..GROUPS).map(|layer| Group::GateUp(
            projection(&format!("blk.{layer}.ffn_gate.weight")),
            projection(&format!("blk.{layer}.ffn_up.weight")),
        )).collect()
    } else {
        assert_eq!(format, "q8_0");
        let info = file.header().tensor("output.weight").expect("Qwen2 output tensor");
        assert_eq!(info.ty, TensorType::Q8_0);
        assert_eq!(info.dims, [COLS as u64, 151936]);
        let rows = 6144;
        let bytes = rows * COLS / info.ty.block_len() * info.ty.block_bytes();
        file.tensor_data(info).chunks_exact(bytes).take(GROUPS)
            .map(|data| Group::Head(Matrix::new(info.ty, data, rows, COLS))).collect()
    }
}

fn storage_read_bytes() -> u64 {
    std::fs::read_to_string("/proc/self/io").expect("read io counters").lines()
        .find_map(|line| line.strip_prefix("read_bytes: "))
        .expect("read_bytes counter").parse().expect("numeric read_bytes")
}

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let [_, model, format, threads, order] = args.as_slice() else {
        panic!("usage: weight-locality MODEL q5_0|q8_0 THREADS hot|rotating");
    };
    assert!(order == "hot" || order == "rotating");
    rayon::ThreadPoolBuilder::new().num_threads(threads.parse().unwrap()).build_global().unwrap();
    let file = GgufFile::open(Path::new(model)).unwrap();
    let groups = make_groups(&file, format);
    assert_eq!(groups.len(), GROUPS);
    let bytes = groups[0].bytes();
    assert!(groups.iter().all(|group| group.bytes() == bytes));
    let x: Vec<_> = (0..COLS).map(|i| ((i * 37 % 127) as f32 - 63.0) / 63.0).collect();
    let mut left = vec![0.0; 6144];
    let mut right = vec![0.0; 4864];
    let mut measure = |hot: bool| {
        // Train the worker pool and set the condition before timing.
        for index in 0..GROUPS {
            groups[if hot { 0 } else { index }].call(&x, &mut left, &mut right);
        }
        let read_before = storage_read_bytes();
        let start = Instant::now();
        let mut checksum = 0.0_f64;
        for _ in 0..PASSES {
            for index in 0..GROUPS {
                let group = &groups[if hot { 0 } else { index }];
                group.call(&x, &mut left, &mut right);
                checksum += f64::from(black_box(left[113])) + f64::from(black_box(right[127]));
            }
        }
        let seconds = start.elapsed().as_secs_f64();
        let read_after = storage_read_bytes();
        assert!(checksum.is_finite());
        json!({"pattern": if hot { "hot" } else { "rotating" }, "seconds": seconds,
               "storage_read_bytes": read_after - read_before, "checksum": checksum,
               "logical_gb_s": (bytes * GROUPS * PASSES) as f64 / seconds / 1e9})
    };
    let mut measurements = Vec::new();
    let hot_first = order == "hot";
    for pair in 0..5 {
        let hot = if pair % 2 == 0 { hot_first } else { !hot_first };
        measurements.push(measure(hot));
        measurements.push(measure(!hot));
    }
    println!("{}", json!({"format": format, "threads": rayon::current_num_threads(),
                          "group_bytes": bytes, "groups": GROUPS, "passes": PASSES,
                          "measurements": measurements}));
}
