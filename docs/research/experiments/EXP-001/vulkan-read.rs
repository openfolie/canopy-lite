//! Timestamped streaming reads on the selected Vulkan device.

use std::error::Error;
use std::io;
use std::time::Instant;

use kinetic_vulkan::{Commands, Device, DeviceBuffer, Instance, Kernels};

const BYTES: usize = 128 << 20;
const CHUNK: usize = 1 << 20;
const REPS: usize = 12;

fn main() -> Result<(), Box<dyn Error>> {
    let physical = Instance::new()?
        .physical_devices()?
        .into_iter()
        .find(|device| device.info().name.contains("Intel") && device.info().features.timestamps)
        .ok_or("no Intel device with timestamps")?;
    let device = Device::new(&physical)?;
    let kernels = Kernels::load(&device)?;
    let mut data = DeviceBuffer::<u8>::new(&device, BYTES)?;
    let mut sum = DeviceBuffer::<u32>::new(&device, 1)?;
    sum.zero()?;
    let mut random = 0xcab29ea51u64;
    let mut chunk = vec![0; CHUNK];
    let mut expected = 0u32;
    for bytes in chunk.chunks_exact_mut(4) {
        random ^= random << 13;
        random ^= random >> 7;
        random ^= random << 17;
        let value = random as u32;
        bytes.copy_from_slice(&value.to_le_bytes());
        expected = expected.wrapping_add(value);
    }
    for start in (0..BYTES).step_by(CHUNK) {
        data.copy_range_from(start, &chunk)?;
    }
    expected = expected.wrapping_mul((BYTES / CHUNK) as u32);
    let mut warm = Commands::new(&device)?;
    kernels.read_sum(&data, &sum, &mut warm)?;
    warm.submit()?;
    println!("ready");
    let mut trigger = String::new();
    if io::stdin().read_line(&mut trigger)? == 0 {
        return Err("measurement trigger closed".into());
    }
    let wall_start = Instant::now();
    let mut seconds = 0.0;
    let mut submissions = 0;
    while wall_start.elapsed().as_secs_f64() < 3.0 {
        let mut commands = Commands::new(&device)?;
        let start = commands.timestamp()?;
        for _ in 0..REPS {
            kernels.read_sum(&data, &sum, &mut commands)?;
        }
        let end = commands.timestamp()?;
        seconds += commands.submit()?.seconds(start, end);
        submissions += 1;
    }
    let wall_seconds = wall_start.elapsed().as_secs_f64();
    let dispatches = submissions * REPS;
    let actual = sum.to_vec()?[0];
    assert_eq!(actual, expected.wrapping_mul((dispatches + 1) as u32));
    let stream_bytes = (BYTES * dispatches) as f64;
    println!(
        "{{\"array_bytes\":{BYTES},\"dispatches\":{dispatches},\"gpu_seconds\":{seconds},\"wall_seconds\":{wall_seconds},\"gpu_gb_s\":{},\"wall_gb_s\":{},\"checksum\":{actual}}}",
        stream_bytes / seconds / 1e9,
        stream_bytes / wall_seconds / 1e9,
    );
    Ok(())
}
