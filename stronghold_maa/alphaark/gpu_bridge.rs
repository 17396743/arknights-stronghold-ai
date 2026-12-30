// SPDX-License-Identifier: GPL-3.0-or-later
//! Optional encoder round trip on the existing, serial parent/child pipes.
//! Only the separately built bridge contains this code. Never load a driver here.
use std::io::{self, Read, Write};
use std::sync::atomic::{AtomicU8, Ordering};

const NEW: u8 = 0;
const READY: u8 = 1;
const DISABLED: u8 = 2;
static STATE: AtomicU8 = AtomicU8::new(NEW);

fn exchange(x: &[f32], dim: usize) -> io::Result<Vec<f32>> {
    let mut frame = format!("ENC1 {} {}\n", x.len() / dim, dim).into_bytes();
    for v in x {
        frame.extend_from_slice(&v.to_le_bytes());
    }
    let mut out = io::stdout().lock();
    out.write_all(&frame)?;
    out.flush()?;
    let mut input = io::stdin().lock();
    let mut flag = [0u8];
    input.read_exact(&mut flag)?;
    if flag[0] != 1 {
        return Err(io::ErrorKind::Unsupported.into());
    }
    let mut bytes = vec![0; 4 * x.len()];
    input.read_exact(&mut bytes)?;
    Ok(bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect())
}

pub fn encode(x: &mut [f32], dim: usize, cpu: impl FnOnce(&mut [f32])) {
    let state = STATE.load(Ordering::Relaxed);
    if state == DISABLED || !matches!(dim, 128 | 192) || x.is_empty()
        || x.len() % dim != 0 || x.len() > 128 * dim
        || std::env::var("STRONGHOLD_GPU_BRIDGE").as_deref() != Ok("1")
    {
        return cpu(x);
    }
    let result = exchange(x, dim);
    if let Ok(y) = result {
        if y.iter().all(|v| v.is_finite()) {
            if state == READY {
                x.copy_from_slice(&y);
                return;
            }
            cpu(x);
            let ok = x.iter().zip(&y).all(|(a,b)| (a-b).abs() <= 0.002 + 0.0002 * a.abs());
            STATE.store(if ok { READY } else { DISABLED }, Ordering::Relaxed);
            println!("ENC1 {}", if ok { "ready" } else { "mismatch" });
            return;
        }
    }
    STATE.store(DISABLED, Ordering::Relaxed);
    cpu(x);
}
