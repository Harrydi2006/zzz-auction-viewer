// Ordered tilings. The Python bridge owns every allocation. Positions are
// 0..119, so a mask fits u128; the wire format only needs 8-byte alignment.
extern crate core;
use self::core::slice::from_raw_parts_mut as buffer;
type Row = [u64; 36]; // mask lo/hi, weight, correction, length, pivot count, 120 (shape,pos) pairs
type Move = [u64; 6]; // mask lo/hi, transition, correction, shape, pivot
type Entry = [u64; 3];
fn mask(a: &[u64]) -> u128 {
    a[0] as u128 | ((a[1] as u128) << 64)
}

// CPython Random.random() consumes two tempered MT19937 words per draw.
// Advance the caller's state even across resampling and failed proposals.
pub(super) struct Stream<'a>(pub(super) &'a mut [u32; 625]);
impl Stream<'_> {
    pub(super) fn word(&mut self) -> u32 {
        let a = &mut self.0;
        if a[624] >= 624 {
            for i in 0..624 {
                let x = (a[i] & 0x80000000) | (a[(i + 1) % 624] & 0x7fffffff);
                a[i] = a[(i + 397) % 624] ^ (x >> 1) ^ ((x & 1).wrapping_mul(0x9908b0df));
            }
            a[624] = 0;
        }
        let mut y = a[a[624] as usize];
        a[624] += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c5680;
        y ^= (y << 15) & 0xefc60000;
        y ^ (y >> 18)
    }
    pub(super) fn draw(&mut self) -> f64 {
        let hi = self.word() >> 5;
        let lo = self.word() >> 6;
        ((hi as u64) << 26 | lo as u64) as f64 / 9007199254740992.
    }
}
fn hash(m: u128) -> usize {
    ((m as u64 ^ ((m >> 64) as u64).rotate_left(23)).wrapping_mul(0x9e3779b97f4a7c15) >> 48)
        as usize
}
struct Board<'a> {
    moves: &'a [Move],
    offsets: &'a [u64; 121],
    cache: &'a mut [Entry],
    seen: &'a mut [[u64; 2]],
    nodes: usize,
}
impl Board<'_> {
    fn suffix(&mut self, m: u128) -> f64 {
        if m == 0 {
            return 1.;
        }
        let i = hash(m);
        if mask(&self.cache[i]) == m {
            return f64::from_bits(self.cache[i][2]);
        }
        let pos = m.trailing_zeros() as usize;
        let mut total = 0.;
        for j in self.offsets[pos]..self.offsets[pos + 1] {
            let edge = &self.moves[j as usize];
            let b = mask(edge);
            if b & !m == 0 {
                total += f64::from_bits(edge[2]) * self.suffix(m ^ b);
            }
        }
        self.cache[i] = [m as u64, (m >> 64) as u64, total.to_bits()];
        total
    }
    fn step(&mut self, r: &mut Row, stop: u32, rng: &mut Stream, shape: f64) -> f64 {
        let mut m = mask(r);
        let mut w = f64::from_bits(r[2]);
        while m.trailing_zeros() < stop {
            if self.nodes < 16384 {
                let mut i = hash(m);
                while self.seen[i][0] | self.seen[i][1] != 0 && mask(&self.seen[i]) != m {
                    i = (i + 1) & 65535;
                }
                if mask(&self.seen[i]) != m {
                    self.nodes += 1;
                    self.seen[i] = [m as u64, (m >> 64) as u64];
                }
            }
            let pos = m.trailing_zeros() as usize;
            let mut parts = [core::mem::MaybeUninit::uninit(); 32];
            let mut len = 0;
            let mut z = 0.;
            for j in self.offsets[pos]..self.offsets[pos + 1] {
                let edge = &self.moves[j as usize];
                let b = mask(edge);
                if b & !m != 0 {
                    continue;
                }
                let child = m ^ b;
                let look = if child.count_ones() <= 12 {
                    self.suffix(child)
                } else {
                    1.
                };
                if look == 0. {
                    continue;
                }
                z += f64::from_bits(edge[2]) * look;
                parts[len].write((z, j as usize, look));
                len += 1;
            }
            if len == 0 {
                return 0.;
            }
            // Only the initialized prefix is searched.
            let parts = unsafe {
                core::slice::from_raw_parts(parts.as_ptr().cast::<(f64, usize, f64)>(), len)
            };
            let u = rng.draw() * z;
            let mut i = 0;
            while i + 1 < len && u >= parts[i].0 {
                i += 1;
            }
            let (_, j, look) = parts[i];
            let edge = &self.moves[j];
            m ^= mask(edge);
            let p = r[4] as usize;
            let slot = &mut r[6 + p / 4];
            let shift = (p % 4) * 16;
            *slot = (*slot & !(65535 << shift)) | ((edge[4] | ((pos as u64) << 8)) << shift);
            r[4] += 1;
            w *= z * (f64::from_bits(edge[3]) / look);
            if edge[5] != 0 {
                r[5] += 1;
                w *= shape;
                r[3] = (f64::from_bits(r[3]) / shape).to_bits();
            }
        }
        r[0] = m as u64;
        r[1] = (m >> 64) as u64;
        r[2] = w.to_bits();
        w
    }
}
fn copy_path(src: &Row, dst: &mut Row) {
    for i in 0..6 + (src[4] as usize + 3) / 4 {
        dst[i] = src[i];
    }
}

// SAFETY: see particle_layout.py for buffer sizes and nonaliasing. Returns
// surviving rows, 0 on impossible tiling, -1 on cooperative cancellation.
#[no_mangle]
pub unsafe extern "C" fn particle_layout(
    rows: *mut Row,
    n: usize,
    moves: *const Move,
    offsets: *const [u64; 121],
    state: *mut [u32; 625],
    shape: f64,
    cache: *mut Entry,
    seen: *mut [u64; 2],
    stats: *mut [u64; 3],
    cancel: extern "C" fn() -> i32,
) -> i32 {
    // Preserve the original three-word ABI for older bridges.
    let mut info = [0u64; 4];
    let result = particle_layout_mass(rows, n, moves, offsets, state, shape, cache, seen, &mut info, cancel);
    *stats = [info[0], info[1], info[2]];
    result
}

// Fourth word returns the product of pre-resampling mean weights.
#[no_mangle]
pub unsafe extern "C" fn particle_layout_mass(
    rows: *mut Row,
    n: usize,
    moves: *const Move,
    offsets: *const [u64; 121],
    state: *mut [u32; 625],
    shape: f64,
    cache: *mut Entry,
    seen: *mut [u64; 2],
    stats: *mut [u64; 4],
    cancel: extern "C" fn() -> i32,
) -> i32 {
    let offsets = &*offsets;
    let mut board = Board {
        moves: core::slice::from_raw_parts(moves, offsets[120] as usize),
        offsets,
        cache: buffer(cache, 65536),
        seen: buffer(seen, 65536),
        nodes: 0,
    };
    let mut rng = Stream(&mut *state);
    let (mut current, mut next) = buffer(rows, n * 2).split_at_mut(n);
    let mut count = n;
    let mut normalizer = 1.0_f64;
    let mut flips = 0;
    let mut resets = 0;
    for stop in [24, 48, 72, 96, 120] {
        let mut used = 0;
        let mut sum = 0.;
        let mut sq = 0.;
        for i in 0..count {
            if i % 64 == 0 && cancel() != 0 {
                return -1;
            }
            let w = board.step(&mut current[i], stop, &mut rng, shape);
            if w != 0. {
                if used != i {
                    let (a, b) = current.split_at_mut(i);
                    copy_path(&b[0], &mut a[used]);
                }
                used += 1;
                sum += w;
                sq += w * w;
            }
        }
        if sum == 0. {
            return 0;
        }
        count = used;
        if stop < 120 && sum * sum < 0.55 * n as f64 * sq {
            normalizer *= sum / n as f64;
            let mut u = rng.draw() * sum / n as f64;
            let mut prev = 0.;
            let mut j = 0;
            for r in &current[..count] {
                prev += f64::from_bits(r[2]);
                while u < prev && j < n {
                    copy_path(r, &mut next[j]);
                    next[j][2] = 1f64.to_bits();
                    j += 1;
                    u += sum / n as f64;
                }
            }
            if j != n {
                return 0;
            }
            core::mem::swap(&mut current, &mut next);
            flips ^= 1;
            resets += 1;
            count = n;
        }
    }
    *stats = [flips, resets, board.nodes as u64, normalizer.to_bits()];
    count as i32
}
