//! Host-side work of one Qwen3-Embedding layer for qembed.py, native: every
//! function runs one pass over the rows in rayon threads with the GIL
//! released, and writes bf16 results (round to nearest even, as bit
//! patterns u16) straight into the NPU's input buffer of the next product.
//!
//! Shapes (T = tokens of the batch; buffers have >= T rows):
//!   rmsnorm_bf16          x [T, D] f32, w [D] -> out [.., D] u16
//!   add_rmsnorm_bf16      h [T, D] += o [T, D]; rmsnorm(h) -> out u16
//!   add_inplace           h [T, D] += d [T, D]
//!   qk_norm_rope          qkv [T, 4096] -> q [T, 2048], k [T, 1024] (qk-norm, RoPE)
//!   attention_bf16        q, k, v (columns 3072.. of qkv) -> out [.., 2048] u16
//!   silu_mul_bf16         gu [T, 6144] -> out [.., 3072] u16 = silu(g) * u

use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyReadwriteArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

const EPS: f32 = 1e-6;
const HEADS: usize = 16;
const KV_HEADS: usize = 8;
const HD: usize = 128;
const QN: usize = HEADS * HD;
const KN: usize = KV_HEADS * HD;
const QKV: usize = QN + 2 * KN;
const FFN: usize = 3072;

#[inline(always)]
fn bf16(x: f32) -> u16 {
    let u = x.to_bits();
    ((u.wrapping_add(0x7FFF + ((u >> 16) & 1))) >> 16) as u16
}

#[inline(always)]
fn sum_sq(x: &[f32]) -> f32 {
    let mut acc = [0f32; 16];
    let mut chunks = x.chunks_exact(16);
    for c in &mut chunks {
        for i in 0..16 {
            acc[i] += c[i] * c[i];
        }
    }
    let mut s: f32 = acc.iter().sum();
    for v in chunks.remainder() {
        s += v * v;
    }
    s
}

#[inline(always)]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 16];
    for (ca, cb) in a.chunks_exact(16).zip(b.chunks_exact(16)) {
        for i in 0..16 {
            acc[i] += ca[i] * cb[i];
        }
    }
    acc.iter().sum()
}

/// e^x for f32 (relative error ~2e-7), branch-free so loops vectorize.
#[inline(always)]
fn fast_exp(x: f32) -> f32 {
    let x = x.clamp(-87.0, 88.0);
    let t = x * std::f32::consts::LOG2_E;
    let fi = t.floor();
    let f = t - fi;
    // 2^f on [0, 1): minimax polynomial, degree 6
    let p = 1.0 + f * (0.693_147_2 + f * (0.240_226_5 + f * (0.055_504_11
        + f * (0.009_618_129 + f * (0.001_333_355_8 + f * 0.000_154_035_3)))));
    p * f32::from_bits(((fi as i32 + 127) as u32) << 23)
}

#[inline(always)]
fn rms_scale(x: &[f32]) -> f32 {
    1.0 / (sum_sq(x) / x.len() as f32 + EPS).sqrt()
}

fn check(cond: bool, what: &str) -> PyResult<()> {
    if cond {
        Ok(())
    } else {
        Err(PyValueError::new_err(what.to_string()))
    }
}

#[pyfunction]
fn set_threads(n: usize) -> PyResult<()> {
    rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .build_global()
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
fn rmsnorm_bf16(
    py: Python<'_>,
    x: PyReadonlyArray2<f32>,
    w: PyReadonlyArray1<f32>,
    mut out: PyReadwriteArray2<u16>,
) -> PyResult<()> {
    let (t, d) = (x.shape()[0], x.shape()[1]);
    check(out.shape()[1] == d && out.shape()[0] >= t && w.len() == d, "rmsnorm_bf16: shapes")?;
    let (x, w, o) = (x.as_slice()?, w.as_slice()?, out.as_slice_mut()?);
    py.allow_threads(|| {
        o[..t * d].par_chunks_mut(d).zip(x.par_chunks(d)).for_each(|(o, x)| {
            let s = rms_scale(x);
            for i in 0..d {
                o[i] = bf16(x[i] * s * w[i]);
            }
        })
    });
    Ok(())
}

#[pyfunction]
fn add_rmsnorm_bf16(
    py: Python<'_>,
    mut h: PyReadwriteArray2<f32>,
    o: PyReadonlyArray2<f32>,
    w: PyReadonlyArray1<f32>,
    mut out: PyReadwriteArray2<u16>,
) -> PyResult<()> {
    let (t, d) = (h.shape()[0], h.shape()[1]);
    check(o.shape()[0] == t && o.shape()[1] == d && out.shape()[1] == d && out.shape()[0] >= t,
          "add_rmsnorm_bf16: shapes")?;
    let (h, o, w, out) = (h.as_slice_mut()?, o.as_slice()?, w.as_slice()?, out.as_slice_mut()?);
    py.allow_threads(|| {
        out[..t * d].par_chunks_mut(d).zip(h.par_chunks_mut(d)).zip(o.par_chunks(d)).for_each(|((y, h), o)| {
            for i in 0..d {
                h[i] += o[i];
            }
            let s = rms_scale(h);
            for i in 0..d {
                y[i] = bf16(h[i] * s * w[i]);
            }
        })
    });
    Ok(())
}

#[pyfunction]
fn add_inplace(py: Python<'_>, mut h: PyReadwriteArray2<f32>, d: PyReadonlyArray2<f32>) -> PyResult<()> {
    check(h.shape() == d.shape(), "add_inplace: shapes")?;
    let n = h.shape()[1];
    let (h, d) = (h.as_slice_mut()?, d.as_slice()?);
    py.allow_threads(|| {
        h.par_chunks_mut(n).zip(d.par_chunks(n)).for_each(|(h, d)| {
            for i in 0..n {
                h[i] += d[i];
            }
        })
    });
    Ok(())
}

#[inline(always)]
fn norm_rope(src: &[f32], w: &[f32], cos: &[f32], sin: &[f32], dst: &mut [f32]) {
    let s = rms_scale(src);
    let half = HD / 2;
    for i in 0..half {
        let x1 = src[i] * s * w[i];
        let x2 = src[i + half] * s * w[i + half];
        dst[i] = x1 * cos[i] - x2 * sin[i];
        dst[i + half] = x2 * cos[i] + x1 * sin[i];
    }
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn qk_norm_rope(
    py: Python<'_>,
    qkv: PyReadonlyArray2<f32>,
    qw: PyReadonlyArray1<f32>,
    kw: PyReadonlyArray1<f32>,
    cos: PyReadonlyArray2<f32>,
    sin: PyReadonlyArray2<f32>,
    mut q: PyReadwriteArray2<f32>,
    mut k: PyReadwriteArray2<f32>,
) -> PyResult<()> {
    let t = qkv.shape()[0];
    check(qkv.shape()[1] == QKV && cos.shape() == [t, HD / 2] && sin.shape() == [t, HD / 2]
          && q.shape() == [t, QN] && k.shape() == [t, KN], "qk_norm_rope: shapes")?;
    let (qkv, qw, kw, cos, sin) = (qkv.as_slice()?, qw.as_slice()?, kw.as_slice()?, cos.as_slice()?, sin.as_slice()?);
    let (q, k) = (q.as_slice_mut()?, k.as_slice_mut()?);
    py.allow_threads(|| {
        q.par_chunks_mut(QN).zip(k.par_chunks_mut(KN)).enumerate().for_each(|(r, (qr, kr))| {
            let row = &qkv[r * QKV..(r + 1) * QKV];
            let (c, s) = (&cos[r * HD / 2..(r + 1) * HD / 2], &sin[r * HD / 2..(r + 1) * HD / 2]);
            for h in 0..HEADS {
                norm_rope(&row[h * HD..(h + 1) * HD], qw, c, s, &mut qr[h * HD..(h + 1) * HD]);
            }
            for h in 0..KV_HEADS {
                norm_rope(&row[QN + h * HD..QN + (h + 1) * HD], kw, c, s, &mut kr[h * HD..(h + 1) * HD]);
            }
        })
    });
    Ok(())
}

/// Causal GQA attention of the packed texts (starts / lens of each text);
/// one task per (text, query head, block of BLOCK query rows): every key and
/// value row is loaded once per block and used for all its query rows.
#[pyfunction]
fn attention_bf16(
    py: Python<'_>,
    q: PyReadonlyArray2<f32>,
    k: PyReadonlyArray2<f32>,
    qkv: PyReadonlyArray2<f32>,
    starts: Vec<usize>,
    lens: Vec<usize>,
    mut out: PyReadwriteArray2<u16>,
) -> PyResult<()> {
    let t = q.shape()[0];
    check(q.shape()[1] == QN && k.shape() == [t, KN] && qkv.shape() == [t, QKV] && out.shape()[1] == QN
          && out.shape()[0] >= t && starts.len() == lens.len()
          && starts.iter().zip(&lens).all(|(s, n)| s + n <= t), "attention_bf16: shapes")?;
    let (q, k, qkv) = (q.as_slice()?, k.as_slice()?, qkv.as_slice()?);
    let out = out.as_slice_mut()?;
    const BLOCK: usize = 32;
    let mut tasks = Vec::new();
    for (&s0, &n) in starts.iter().zip(&lens) {
        for h in 0..HEADS {
            let mut a = 0;
            while a < n {
                tasks.push((s0, h, a, (a + BLOCK).min(n)));
                a += BLOCK;
            }
        }
    }
    let out_ptr = out.as_mut_ptr() as usize;
    let scale = 1.0 / (HD as f32).sqrt();
    py.allow_threads(|| {
        tasks.par_iter().for_each(|&(s0, h, a, b)| {
            let g = h / (HEADS / KV_HEADS);
            let rows = b - a;
            let mut qb = vec![0f32; rows * HD];                     // the block's queries, scaled
            for r in 0..rows {
                let src = &q[(s0 + a + r) * QN + h * HD..(s0 + a + r) * QN + (h + 1) * HD];
                for d in 0..HD {
                    qb[r * HD + d] = src[d] * scale;
                }
            }
            let mut sc = vec![f32::NEG_INFINITY; rows * b];          // scores [row][key]
            for j in 0..b {
                let kj = &k[(s0 + j) * KN + g * HD..(s0 + j) * KN + (g + 1) * HD];
                let r0 = j.saturating_sub(a);                       // rows that see key j
                for r in r0..rows {
                    sc[r * b + j] = dot(&qb[r * HD..(r + 1) * HD], kj);
                }
            }
            for r in 0..rows {
                let row = &mut sc[r * b..r * b + a + r + 1];
                let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut z = 0f32;
                for x in row.iter_mut() {
                    *x = fast_exp(*x - m);
                    z += *x;
                }
                let inv = 1.0 / z;
                row.iter_mut().for_each(|x| *x *= inv);
            }
            let mut acc = vec![0f32; rows * HD];
            for j in 0..b {
                let vj = &qkv[(s0 + j) * QKV + QN + KN + g * HD..(s0 + j) * QKV + QN + KN + (g + 1) * HD];
                for r in j.saturating_sub(a)..rows {
                    let p = sc[r * b + j];
                    let ar = &mut acc[r * HD..(r + 1) * HD];
                    for d in 0..HD {
                        ar[d] += p * vj[d];
                    }
                }
            }
            for r in 0..rows {
                // each (row, head) slot is written by exactly one task
                let dst = unsafe {
                    std::slice::from_raw_parts_mut((out_ptr as *mut u16).add((s0 + a + r) * QN + h * HD), HD)
                };
                for d in 0..HD {
                    dst[d] = bf16(acc[r * HD + d]);
                }
            }
        })
    });
    Ok(())
}

#[pyfunction]
fn silu_mul_bf16(py: Python<'_>, gu: PyReadonlyArray2<f32>, mut out: PyReadwriteArray2<u16>) -> PyResult<()> {
    let t = gu.shape()[0];
    check(gu.shape()[1] == 2 * FFN && out.shape()[1] == FFN && out.shape()[0] >= t, "silu_mul_bf16: shapes")?;
    let (gu, out) = (gu.as_slice()?, out.as_slice_mut()?);
    py.allow_threads(|| {
        out[..t * FFN].par_chunks_mut(FFN).zip(gu.par_chunks(2 * FFN)).for_each(|(o, r)| {
            let (g, u) = r.split_at(FFN);
            for i in 0..FFN {
                let x = g[i];
                o[i] = bf16(x / (1.0 + fast_exp(-x)) * u[i]);
            }
        })
    });
    Ok(())
}

#[pymodule]
fn qembed_host(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(set_threads, m)?)?;
    m.add_function(wrap_pyfunction!(rmsnorm_bf16, m)?)?;
    m.add_function(wrap_pyfunction!(add_rmsnorm_bf16, m)?)?;
    m.add_function(wrap_pyfunction!(add_inplace, m)?)?;
    m.add_function(wrap_pyfunction!(qk_norm_rope, m)?)?;
    m.add_function(wrap_pyfunction!(attention_bf16, m)?)?;
    m.add_function(wrap_pyfunction!(silu_mul_bf16, m)?)?;
    Ok(())
}
