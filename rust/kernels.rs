// No allocator, CRT, or Python runtime dependencies. All buffers belong to NumPy.
// ABI: nonaliasing contiguous arrays, shapes and dtype checked in kernels.py.
#![cfg_attr(windows, no_std)]
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;
#[cfg(windows)]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    loop {
        core::hint::spin_loop()
    }
}
#[no_mangle]
pub static _fltused: i32 = 0;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn horizontal(x: __m256i) -> i64 {
    let a = _mm_add_epi64(_mm256_castsi256_si128(x), _mm256_extracti128_si256::<1>(x));
    _mm_cvtsi128_si64(a) + _mm_extract_epi64::<1>(a)
}

// One pass for total price, area and all five grade counts and areas.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn vector(q: *const i64, a: *const i64, v: *const i64, n: usize, d: *mut i64) -> usize {
    let z = _mm256_setzero_si256();
    let (mut area, mut price) = (z, z);
    let mut counts = [z; 5];
    let mut cells = [z; 5];
    let mut j = 0;
    while j + 4 <= n {
        let grade = _mm256_loadu_si256(q.add(j).cast());
        let size = _mm256_loadu_si256(a.add(j).cast());
        area = _mm256_add_epi64(area, size);
        price = _mm256_add_epi64(price, _mm256_loadu_si256(v.add(j).cast()));
        for k in 0..5 {
            let hit = _mm256_cmpeq_epi64(grade, _mm256_set1_epi64x(k as i64 + 1));
            counts[k] = _mm256_sub_epi64(counts[k], hit);
            cells[k] = _mm256_add_epi64(cells[k], _mm256_and_si256(hit, size));
        }
        j += 4;
    }
    *d = horizontal(price);
    *d.add(1) = horizontal(area);
    for k in 0..5 {
        *d.add(2 + k) = horizontal(cells[k]);
        *d.add(7 + k) = horizontal(counts[k]);
    }
    j
}
#[no_mangle]
pub unsafe extern "C" fn summarize(
    q: *const i64,
    a: *const i64,
    v: *const i64,
    r: usize,
    n: usize,
    out: *mut i64,
    _simd: i32,
) {
    for i in 0..r {
        let d = out.add(12 * i);
        let start = i * n;
        #[cfg(not(target_arch = "x86_64"))]
        let j = 0;
        #[cfg(target_arch = "x86_64")]
        let j = if _simd != 0 {
            vector(q.add(start), a.add(start), v.add(start), n, d)
        } else {
            0
        };
        for t in start + j..start + n {
            let g = *q.add(t) as usize;
            *d += *v.add(t);
            *d.add(1) += *a.add(t);
            if g > 0 && g <= 5 {
                *d.add(1 + g) += *a.add(t);
                *d.add(6 + g) += 1;
            }
        }
    }
}

// Fused truncated price-polynomial updates. Do not contract into FMA:
// posterior probabilities must use the same rounding as the scalar solver.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn axpy(dst: *mut f64, src: *const f64, n: usize, p: f64) -> usize {
    let factor = _mm256_set1_pd(p);
    let mut j = 0;
    while j + 4 <= n {
        let x = _mm256_loadu_pd(src.add(j));
        let y = _mm256_loadu_pd(dst.add(j));
        _mm256_storeu_pd(dst.add(j), _mm256_add_pd(y, _mm256_mul_pd(x, factor)));
        j += 4;
    }
    j
}
#[no_mangle]
pub unsafe extern "C" fn polynomial(
    dst: *mut f64,
    m: usize,
    src: *const f64,
    n: usize,
    step: usize,
    shifts: *const i64,
    weights: *const f64,
    k: usize,
    _simd: i32,
) {
    if step == 0 {
        return;
    }
    for i in 0..k {
        let offset = *shifts.add(i) as usize;
        if offset >= m {
            continue;
        }
        let p = *weights.add(i);
        let size = n.min(1 + (m - 1 - offset) / step);
        let d = dst.add(offset);
        #[cfg(not(target_arch = "x86_64"))]
        let start = 0;
        #[cfg(target_arch = "x86_64")]
        let start = if _simd != 0 && step == 1 {
            axpy(d, src, size, p)
        } else {
            0
        };
        for j in start..size {
            *d.add(j * step) += p * *src.add(j);
        }
    }
}

// Sort only contributing catalogue slots, descending by (price,pool,column).
// Zero means excluded. The rank table is built once per scope.
#[no_mangle]
pub unsafe extern "C" fn rank_slots(
    keys: *const i32,
    r: usize,
    n: usize,
    sorted: *mut i32,
    cols: *mut i32,
) {
    for i in 0..r {
        let offset = i * n;
        let mut end = offset;
        for j in 0..n {
            let rank = *keys.add(offset + j);
            if rank <= 0 {
                continue;
            }
            let mut pos = end;
            while pos > offset && *sorted.add(pos - 1) <= rank {
                *sorted.add(pos) = *sorted.add(pos - 1);
                *cols.add(pos) = *cols.add(pos - 1);
                pos -= 1;
            }
            *sorted.add(pos) = rank;
            *cols.add(pos) = j as i32;
            end += 1;
        }
    }
}

// Backward sample from the exact two-lattice conditional distribution.
// NumPy owns all suffix tables for the duration of this synchronous call.
// Rows: column, side, offset, step, length, data, base, stride, length,
// data, first option, end option. side 2 denotes a constant slot.
#[no_mangle]
pub unsafe extern "C" fn backward(
    paths: *const i64,
    options: *const f64,
    codes: *const f64,
    split: *const i64,
    goal: i64,
    draws: *const f64,
    out: *mut i64,
    rows: usize,
    cols: usize,
) -> i32 {
    for i in 0..rows {
        let left = *split.add(i);
        let mut sums = [left, goal - left, 0];
        let u = draws.add(i * (2 * cols + 1));
        for j in 0..cols {
            let p = paths.add(j * 12);
            let col = *p as usize;
            let side = *p.add(1) as usize;
            if col >= cols || side > 2 {
                return 1;
            }
            let amount = sums[side];
            let mut pick = *p.add(10) as usize;
            if side != 2 {
                let ix = ((amount - *p.add(6)) / *p.add(7)) as usize;
                if ix >= *p.add(8) as usize {
                    return 2;
                }
                let mut target = *u.add(2 * col + 1) * *(*p.add(9) as *const f64).add(ix);
                let residual = amount - *p.add(2);
                let mut found = false;
                for k in pick..*p.add(11) as usize {
                    let opt = options.add(k * 4);
                    let delta = residual - (*opt as i64);
                    let step = *p.add(3);
                    if delta < 0 || delta % step != 0 {
                        continue;
                    }
                    let idx = (delta / step) as usize;
                    if idx >= *p.add(4) as usize {
                        continue;
                    }
                    let mass = *(*p.add(5) as *const f64).add(idx);
                    if mass > 0.0 {
                        found = true;
                        pick = k;
                        target -= mass * *opt.add(1);
                        if target < 0.0 {
                            break;
                        }
                    }
                }
                if !found {
                    return 3;
                }
                sums[side] -= *options.add(4 * pick) as i64;
            }
            let opt = options.add(4 * pick);
            let begin = *opt.add(2) as usize;
            let end = *opt.add(3) as usize;
            let t = *u.add(2 * col + 2) * *codes.add(end * 2 - 1);
            let mut k = begin;
            while k < end && t >= *codes.add(2 * k + 1) {
                k += 1;
            }
            if k == end {
                return 4;
            }
            *out.add(i * cols + col) = *codes.add(2 * k) as i64;
        }
        if sums[0] != 0 || sums[1] != 0 {
            return 5;
        }
    }
    0
}

mod particles;
mod sampling;
mod placement;
mod residual;
