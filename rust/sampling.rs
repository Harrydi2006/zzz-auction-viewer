// All arrays are supplied by valuation/sampling.py. No heap or platform CRT.
use super::particles::Stream;
extern crate core;
use self::core::slice::{from_raw_parts as read, from_raw_parts_mut as write};

const GRADES: usize = 5;
const WIDTH: usize = 121;
// option count, area, denominator, then one probability per grade
type Group = [f64; 8];
type Cell = [i32; 2]; // group, position
fn rank(g: &Group) -> (i32, i32) {
    (g[0] as i32, -(g[1] as i32))
}

// Fill suffix feasibility tables, indexed by (grade, suffix length, count).
// Each u128 carries the feasible areas 0..120 for that count.
fn feasible(cells: &[Cell], groups: &[Group], grade: usize, dp: &mut [u128]) {
    dp[0] = 1;
    for (i, cell) in cells.iter().rev().enumerate() {
        let g = &groups[cell[0] as usize];
        let has = g[3 + grade] > 0.;
        let skip = !has || g[0] > 1.;
        let prev = i * WIDTH;
        for k in 0..=i + 1 {
            let mut bits = if skip && k <= i { dp[prev + k] } else { 0 };
            if has && k > 0 {
                bits |= dp[prev + k - 1] << (g[1] as u32);
            }
            dp[prev + WIDTH + k] = bits;
        }
    }
}

// SAFETY: caller supplies contiguous, disjoint arrays sized by n and offsets,
// a 16-byte aligned scratch array and a validated CPython Random state.
#[no_mangle]
pub unsafe extern "C" fn assign_grades(
    n: usize,
    ng: usize,
    groups: *const Group,
    cells: *mut Cell,
    offsets: *const usize,
    counts: *mut [i32; 5],
    areas: *const [i32; 5],
    weights: *mut f64,
    state: *mut [u32; 625],
    scratch: *mut u128,
    stop: extern "C" fn() -> i32,
) -> i32 {
    let groups = read(groups, ng);
    let offsets = read(offsets, n + 1);
    let cells = write(cells, offsets[n]);
    let counts = write(counts, n);
    let weights = write(weights, n);
    let mut rng = Stream(&mut *state);
    let dp = write(scratch, GRADES * WIDTH * WIDTH);
    for row in 0..n {
        if row % 64 == 0 && stop() != 0 {
            return -1;
        }
        if weights[row] == 0. {
            continue;
        }
        let path = &mut cells[offsets[row]..offsets[row + 1]];
        let mut pending = *areas;
        let count = &mut counts[row];
        // Stable insertion sort, same ordering for ties as list.sort.
        for i in 1..path.len() {
            let item = path[i];
            let key = rank(&groups[item[0] as usize]);
            let mut j = i;
            while j > 0 && rank(&groups[path[j - 1][0] as usize]) > key {
                path[j] = path[j - 1];
                j -= 1;
            }
            path[j] = item;
        }
        for g in 0..GRADES {
            if pending[g] >= 0 {
                feasible(path, groups, g, &mut dp[g * WIDTH * WIDTH..]);
            }
        }
        let mut k = path.len();
        let mut complete = true;
        for cell in path {
            k -= 1;
            let opts = &groups[cell[0] as usize];
            let area = opts[1] as i32;
            let mut z = 0.;
            let mut cdf = [0.; 5];
            let mut last = 0;
            'candidate: for j in 0..GRADES {
                if count[j] <= 0 || opts[j + 3] == 0. {
                    continue;
                }
                for g in 0..GRADES {
                    if pending[g] < 0 {
                        continue;
                    }
                    let left = pending[g] - if g == j { area } else { 0 };
                    let num = (count[g] - (g == j) as i32) as usize;
                    if num > k
                        || !(0..=120).contains(&left)
                        || (dp[(g * WIDTH + k) * WIDTH + num] >> left) & 1 == 0
                    {
                        continue 'candidate;
                    }
                }
                z += opts[j + 3] * count[j] as f64;
                cdf[j] = z;
                last = j;
            }
            if z == 0. {
                weights[row] = 0.;
                complete = false;
                break;
            }
            let u = rng.draw() * z;
            let mut pick = 0;
            while pick < last && u >= cdf[pick] {
                pick += 1;
            }
            weights[row] *= z / ((k + 1) as f64 * opts[2]);
            count[pick] -= 1;
            if pending[pick] >= 0 {
                pending[pick] -= area;
            }
            cell[0] = cell[0] * 5 + pick as i32;
        }
        if complete
            && (count.iter().any(|&x| x != 0)
                || pending.iter().any(|&x| x > 0)
                || !(weights[row] > 0. && weights[row].is_finite()))
        {
            return 1;
        }
    }
    0
}

// The draw tape follows first-seen catalogue order, within each bucket in
// row-major order. This preserves Generator.choice's exact random stream.
#[no_mangle]
pub unsafe extern "C" fn fill_items(
    n: usize,
    cols: usize,
    rep: usize,
    slots: *const i32,
    positions: *const i16,
    loc: *mut i16,
    offsets: *const usize,
    ids: *const u16,
    cdf: *const f64,
    cursor: *mut usize,
    draws: *const f64,
    out: *mut u16,
) {
    for i in 0..n {
        let bucket = *slots.add(i) as usize;
        let p = *positions.add(i);
        let row = i / cols;
        let col = i % cols;
        for r in 0..rep {
            let at = (row * rep + r) * cols + col;
            *loc.add(at) = p;
            if bucket == 0 {
                continue;
            }
            let next = cursor.add(bucket);
            let u = *draws.add(*next);
            *next += 1;
            let mut lo = *offsets.add(bucket);
            let mut hi = *offsets.add(bucket + 1);
            while lo + 1 < hi {
                let mid = (lo + hi) / 2;
                if u < *cdf.add(mid - 1) {
                    hi = mid
                } else {
                    lo = mid
                }
            }
            *out.add(at) = *ids.add(lo);
        }
    }
}

// Node = [start, length, minimum, stride, suffix, first option, end option].
// Each suffix is built once. Coefficients are stored in one zeroed arena.
type Node = [usize; 7];
fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

// SAFETY: graph and work buffers are built together by sampling.exact_sum.
// Paths reference the arena only during this call. Draws for zero mass
// groups are never consumed.
#[no_mangle]
pub unsafe extern "C" fn sum_plan(
    nodes: *const Node,
    nn: usize,
    arena: *mut f64,
    options: *const f64,
    codes: *const f64,
    jobs: *const [usize; 7],
    nj: usize,
    steps: *const [usize; 4],
    path: *mut [i64; 12],
    cdf: *mut f64,
    split: *mut i64,
    tape: *const f64,
    result: *mut i64,
    masses: *mut f64,
    simd: i32,
    stop: extern "C" fn() -> i32,
) -> i64 {
    let nodes = read(nodes, nn);
    *arena = 1.;
    for (i, &[start, len, base, d, child, lo, hi]) in nodes.iter().enumerate().skip(1) {
        if i % 128 == 0 && stop() != 0 {
            return -1;
        }
        let [prev, size, floor, g, ..] = nodes[child];
        let step = (g / d).max(1);
        for j in lo..hi {
            let opt = options.add(4 * j);
            let shift = ((*opt as usize + floor - base) / d) as i64;
            super::polynomial(
                arena.add(start),
                len,
                arena.add(prev),
                size,
                step,
                &shift,
                opt.add(1),
                1,
                simd,
            );
        }
    }
    let mut used = 0;
    for (idx, &[l, r, goal, offset, n, rows, output]) in read(jobs, nj).iter().enumerate() {
        if idx % 32 == 0 && stop() != 0 {
            return -1;
        }
        let [x, m, a, d, ..] = nodes[l];
        let [y, k, b, g, ..] = nodes[r];
        if a + b > goal {
            continue;
        }
        let target = goal - a - b;
        let stride = g / gcd(d, g);
        let mut first = (target.saturating_sub((k - 1) * g) + d - 1) / d;
        let last = (target / d).min(m - 1);
        while first <= last && (target - first * d) % g != 0 {
            first += 1
        }
        if first > last {
            continue;
        }
        let count = 1 + (last - first) / stride;
        let mut total = 0.;
        for i in 0..count {
            let j = first + i * stride;
            total += *arena.add(x + j) * *arena.add(y + (target - j * d) / g);
            *cdf.add(i) = total;
        }
        if total == 0. {
            continue;
        }
        *masses.add(idx) = total;
        let draws = tape.add(used);
        for row in 0..rows {
            let t = *draws.add(row * (2 * n + 1)) * total;
            let mut low = 0;
            let mut high = count;
            while low < high {
                let mid = (low + high) / 2;
                if *cdf.add(mid) <= t {
                    low = mid + 1
                } else {
                    high = mid
                }
            }
            if low == count {
                return -2;
            }
            *split.add(row) = (a + (first + low * stride) * d) as i64;
        }
        for i in 0..n {
            let [col, side, id, fixed] = *steps.add(offset + i);
            let [s, len, base, h, ch, lo, hi] = nodes[id];
            let [t, size, bottom, inc, ..] = nodes[ch];
            let (begin, end) = if side == 2 {
                (fixed, fixed + 1)
            } else {
                (lo, hi)
            };
            *path.add(i) = [
                col as i64,
                side as i64,
                bottom as i64,
                inc as i64,
                size as i64,
                arena.add(t) as i64,
                base as i64,
                h as i64,
                len as i64,
                arena.add(s) as i64,
                begin as i64,
                end as i64,
            ];
        }
        let error = super::backward(
            path.cast(),
            options,
            codes,
            split,
            goal as i64,
            draws,
            result.add(output),
            rows,
            n,
        );
        if error != 0 {
            return -10 - error as i64;
        }
        used += rows * (2 * n + 1);
    }
    used as i64
}

// Convert grade assignments straight into row-major draw slots without
// constructing Python tuples for each object. A catalogue can occur under
// several grade labels. Its first actual occurrence defines RNG order.
#[no_mangle]
pub unsafe extern "C" fn stage_slots(
    n: usize,
    cols: usize,
    cells: *const Cell,
    offsets: *const usize,
    masses: *const f64,
    prefix: *const Cell,
    fixed: usize,
    pools: *const i32,
    keys: usize,
    ranks: *mut i32,
    slots: *mut i32,
    positions: *mut i16,
) -> i32 {
    let mut row = 0;
    let mut next = 1;
    for i in 0..n {
        if *masses.add(i) == 0.0 {
            continue;
        }
        let start = *offsets.add(i);
        let width = fixed + *offsets.add(i + 1) - start;
        if width > cols {
            return -1;
        }
        for j in 0..width {
            let [key, pos] = if j < fixed {
                *prefix.add(j)
            } else {
                *cells.add(start + j - fixed)
            };
            if key as usize >= keys {
                return -2;
            }
            let pool = *pools.add(key as usize);
            if pool < 0 || pool as usize >= keys {
                return -3;
            }
            let rank = ranks.add(pool as usize);
            if *rank == 0 {
                *rank = next;
                next += 1;
            }
            *slots.add(row * cols + j) = *rank;
            *positions.add(row * cols + j) = pos as i16;
        }
        row += 1;
    }
    row as i32
}
